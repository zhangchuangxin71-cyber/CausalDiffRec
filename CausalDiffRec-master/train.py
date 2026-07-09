import os
import random
import dgl
import time
import gc
import torch.cuda
import torch.nn as nn
import torch.nn.functional as F
from modules.DNN import DNN
from modules.VGAE import Model
from time import gmtime, strftime
from modules import diffusion as gd
from modules.generator import Graph_Editer

from parameters import args
from utils.evaulate import compute_vgae_loss, compute_vgae_loss_sampled, adjust_loss, compute_loss_para
from utils.input_data import UserItemDataset
from utils.preprocess import mask_test_edges_dgl
from torch.utils.data import DataLoader
from utils.util_loss import *
from modules.rec_model import LGCN_Encoder
from modules.environment_inference import *
from modules.semantic_anchor import SemanticAnchorExtractor, CausalWeightEMA, compute_causal_weights
from modules.fixed_semantic_anchor import FixedSemanticAnchor, EdgeScoreProvider, \
    load_semantic_anchors, load_edge_scores

torch.autograd.set_detect_anomaly(False)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def setup_device():
    return torch.device("cuda:{}".format(0))


def load_datasets(data_name):
    # Datasets with paper-aligned 4-graph splits (train/val/iid_test/ood_test)
    dataset_paths_4 = {
        "yelp_llm": {
            "train": "./dataset/yelp_llm/yelp_llm_train.bin",
            "val": "./dataset/yelp_llm/yelp_llm_val.bin",
            "iid_test": "./dataset/yelp_llm/yelp_llm_iid_test.bin",
            "ood_test": "./dataset/yelp_llm/yelp_llm_ood_test.bin",
        },
        "douban_llm": {
            "train": "./dataset/douban_llm/douban_llm_train.bin",
            "val": "./dataset/douban_llm/douban_llm_val.bin",
            "iid_test": "./dataset/douban_llm/douban_llm_iid_test.bin",
            "ood_test": "./dataset/douban_llm/douban_llm_ood_test.bin",
        },
    }

    # Phase 2 test dataset with 4-graph split (via old resplit)
    if data_name == "yelp_llm_old_resplit":
        base = "./dataset/yelp_llm_old_resplit"
        return {key: dgl.load_graphs(f"{base}/yelp_llm_{key}.bin")[0][0]
                for key in ['train', 'val', 'iid_test', 'ood_test']
                if os.path.exists(f"{base}/yelp_llm_{key}.bin")}

    # Legacy datasets with 2-graph splits (train/test only)
    dataset_paths_2 = {
        "yelp2018": {
            "train": "./dataset/yelp2018/yelp_train_data.bin",
            "test": "./dataset/yelp2018/yelp_test_data.bin",
        },
        "douban": {
            "train": "./dataset/douban/douban_train_data.bin",
            "test": "./dataset/douban/douban_test_data.bin",
        },
        "yelp_small": {
            "train": "./dataset/yelp2018_small/yelp_train_data.bin",
            "test": "./dataset/yelp2018_small/yelp_test_data.bin",
        },
        "douban_small": {
            "train": "./dataset/douban_small/douban_train_data.bin",
            "test": "./dataset/douban_small/douban_test_data.bin",
        },
        "yelp_llm_legacy": {
            "train": "./dataset/yelp_llm/yelp_train_data.bin",
            "test": "./dataset/yelp_llm/yelp_test_data.bin",
        },
    }

    if data_name in dataset_paths_4:
        selected_paths = dataset_paths_4[data_name]
        datasets = {}
        for key, path in selected_paths.items():
            if os.path.exists(path):
                datasets[key] = dgl.load_graphs(path)[0][0]
            else:
                print(f"WARNING: {path} not found, skipping '{key}' split")
        return datasets
    elif data_name in dataset_paths_2:
        selected_paths = dataset_paths_2[data_name]
        datasets = {key: dgl.load_graphs(path)[0][0] for key, path in selected_paths.items()}
        return datasets
    else:
        raise ValueError(f"Unknown dataset: {data_name}")


def prepare_data(graph, device):
    num_nodes = graph.number_of_nodes()
    feats = graph.ndata['feat'].to(device)
    adj_orig = None
    edge_index = torch.stack(graph.edges()).to(device)
    return feats, adj_orig, edge_index, num_nodes


def initialize_models(num_nodes, device, in_dim, mlp_in_dims, mlp_out_dims):
    vgae_model = Model(in_dim, args.hidden1, args.hidden2, device, num_nodes, num_layers=args.gcn_layers).to(device)
    diffusion_model = gd.GaussianDiffusion(gd.ModelMeanType.START_X,
                                           args.noise_schedule, args.noise_scale, args.noise_min,
                                           args.noise_max, args.steps, device).to(device)
    # DNN conditioning size varies by mode
    if args.use_llm_anchors:
        mlp_env_size = args.hidden2 + args.anchor_proj_dim
    elif args.no_semantic:
        mlp_env_size = args.hidden2
    else:
        mlp_env_size = args.hidden2 + args.hidden2
    mlp_model = DNN(mlp_in_dims, mlp_out_dims, args.emb_size, env_size=mlp_env_size,
                    semantic_dim=0, time_type="cat", norm=args.norm,
                    act_func=args.mlp_act_func).to(device)
    rank = getattr(args, 'generator_rank', 64)
    generator = Graph_Editer(args.num_envs, num_nodes, device, rank=rank)
    env_infer_model = EVAE(args.hidden2, args.hidden2).to(device)

    # Edge score provider (Phase 2)
    edge_score_provider = None
    if args.use_llm_anchors and args.llm_edge_score_path:
        edge_score_matrix = load_edge_scores(args.llm_edge_score_path)
        edge_score_provider = EdgeScoreProvider(edge_score_matrix, device='cpu')

    if args.use_llm_anchors:
        # Phase 2: Fixed LLM anchors
        anchor_path = args.llm_anchor_path or f"./dataset/{args.dataset}/llm_semantic_anchors.pt"
        anchors = load_semantic_anchors(anchor_path)
        semantic_extractor = FixedSemanticAnchor(anchors, sem_proj_dim=args.anchor_proj_dim).to(device)
        sem_proj = None  # projection is inside FixedSemanticAnchor
    elif args.no_semantic:
        semantic_extractor = None
        sem_proj = None
    else:
        # Original learned GCN (backward compatible)
        semantic_extractor = SemanticAnchorExtractor(
            in_dim=in_dim, hidden_dim=args.semantic_dim, out_dim=args.semantic_dim, device=device
        ).to(device)
        sem_proj = nn.Linear(args.semantic_dim, args.hidden2).to(device)

    return (vgae_model, diffusion_model, mlp_model, generator, env_infer_model,
            semantic_extractor, sem_proj, edge_score_provider)


def setup_optimizers(models):
    lr = args.learning_rate
    lr2 = args.lr2
    wd2 = args.wd2
    if args.no_semantic:
        optimizers = [
            torch.optim.Adam(models[0].parameters(), lr=lr),
            torch.optim.Adagrad(models[2].parameters(), lr=lr2, weight_decay=wd2),
            torch.optim.Adagrad(models[3].parameters(), lr=lr),
            torch.optim.Adagrad(models[4].parameters(), lr=lr),
        ]
    elif args.use_llm_anchors:
        # Phase 2: no sem_proj optimizer, but FixedSemanticAnchor has learnable sem_proj internally
        optimizers = [
            torch.optim.Adam(models[0].parameters(), lr=lr),           # VGAE
            torch.optim.Adagrad(models[2].parameters(), lr=lr2, weight_decay=wd2),  # MLP/DNN
            torch.optim.Adagrad(models[3].parameters(), lr=lr),        # Generator
            torch.optim.Adagrad(models[4].parameters(), lr=lr),        # EnvInfer
            torch.optim.Adam(models[5].parameters(), lr=lr),           # FixedSemanticAnchor (sem_proj only)
        ]
    else:
        optimizers = [
            torch.optim.Adam(models[0].parameters(), lr=lr),
            torch.optim.Adagrad(models[2].parameters(), lr=lr2, weight_decay=wd2),
            torch.optim.Adagrad(models[3].parameters(), lr=lr),
            torch.optim.Adagrad(models[4].parameters(), lr=lr),
            torch.optim.Adam(models[5].parameters(), lr=lr),
            torch.optim.Adam(models[6].parameters(), lr=lr),
        ]
    return optimizers

def train_model(model, optimizers, device, datasets, user_item_train_inter, num_user, num_item):
    global best_epoch
    graph = datasets['train']
    train_edge_idx = mask_test_edges_dgl(graph)
    train_graph = dgl.edge_subgraph(graph, train_edge_idx, relabel_nodes=False)
    num_edges = train_graph.number_of_edges()
    total_nodes = graph.number_of_nodes()
    num_possible = total_nodes * total_nodes
    # These are kept for backwards compat but no longer used with edge-sampled VGAE loss
    weight_tensor = torch.ones(1)
    norm = num_possible / float((num_possible - num_edges) * 2)
    feats, _, edge_index, num_nodes = prepare_data(graph, device)
    bestPerformance = []
    best_val_measure = None
    measure_result = {}

    # Early stopping state
    patience_counter = 0
    best_val_ndcg = -1.0
    best_model_state = None
    best_epoch_saved = 0

    # Determine available evaluation splits
    has_val = 'val' in datasets and not args.no_val
    has_iid = 'iid_test' in datasets and not args.no_ood
    has_ood = 'ood_test' in datasets and not args.no_ood
    has_test = 'test' in datasets  # legacy fallback

    # Initialize EMA causal weights tracker (on CPU, updated each epoch)
    causal_ema = CausalWeightEMA(num_nodes, momentum=args.ema_momentum, device='cpu')

    # Extract edge_score_provider from model tuple (index 7)
    edge_score_provider = model[7] if len(model) > 7 else None

    for epoch in range(args.epochs):
        total_loss, rec_loss = run_epoch(model, optimizers, feats, edge_index, train_graph, norm, weight_tensor,
                                         device, epoch, user_item_train_inter, num_user, num_item,
                                         causal_ema, train_graph, edge_score_provider)
        print(f"Epoch {epoch + 1}/{args.epochs}, Loss: {total_loss}, Rec_loss: {rec_loss}")

        gc.collect()
        torch.cuda.empty_cache()

        # --- Validation ---
        eval_graph = None
        if has_val:
            eval_graph = datasets['val']
        elif has_test:
            eval_graph = datasets['test']
        elif has_iid:
            eval_graph = datasets['iid_test']

        if eval_graph is not None and (epoch % args.val_interval == 0 or epoch == args.epochs - 1):
            measure, best_epoch = evaluate(eval_graph, epoch, model, device, bestPerformance,
                                           num_user, num_item, causal_ema)
            measure_result[epoch] = measure
            torch.cuda.empty_cache()

            # Extract NDCG@20 for early stopping
            try:
                measure_index = measure.index('Top 20\n')
                measure_input = measure[measure_index:]
                perf = {}
                for m in measure_input[1:]:
                    k, v = m.strip().split(':')
                    perf[k] = float(v)
                current_ndcg = perf.get('NDCG', 0.0)
            except (ValueError, IndexError):
                current_ndcg = 0.0

            if current_ndcg > best_val_ndcg:
                best_val_ndcg = current_ndcg
                best_val_measure = measure
                patience_counter = 0
                # Always save best model state for final evaluation
                best_model_state = [param.state_dict() for param in model
                                    if param is not None and hasattr(param, 'state_dict')]
                best_epoch_saved = epoch + 1
                # Save to disk if requested
                if args.diagnostic or args.save_best:
                    torch.save(best_model_state, f"./checkpoints/{args.dataset}_best_model.pt")
                    print(f"  Saved best model checkpoint to ./checkpoints/{args.dataset}_best_model.pt")
            else:
                patience_counter += 1

            # --- Diagnostic: per-epoch IID/OOD evaluation ---
            if args.diagnostic and has_iid and has_ood:
                for diag_name, diag_graph in [('IID', datasets['iid_test']), ('OOD', datasets['ood_test'])]:
                    diag_measure, _ = evaluate(diag_graph, epoch, model, device, [],
                                               num_user, num_item, causal_ema,
                                               skip_lightgcn=False, verbose=False)
                    # Extract NDCG@20
                    try:
                        idx = diag_measure.index('Top 20\n')
                        perf = {}
                        for m in diag_measure[idx+1:]:
                            k, v = m.strip().split(':')
                            perf[k] = float(v)
                        print(f"  Epoch {epoch+1} {diag_name}: HR@20={perf.get('Hit Ratio',0):.5f} NDCG@20={perf.get('NDCG',0):.5f}")
                    except (ValueError, IndexError):
                        pass

            if args.patience > 0 and patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch + 1} (no improvement for {args.patience} epochs)")
                break

            if args.diagnostic and epoch + 1 >= args.diagnostic_epochs:
                print(f"Diagnostic mode: stopping after {args.diagnostic_epochs} epochs")
                break
        else:
            # No evaluation graph available -- still track the epoch
            measure_result[epoch] = []

    # --- Reload best model state for final evaluation ---
    if best_model_state is not None:
        print(f"\nReloading best model (epoch {best_epoch_saved}, val NDCG={best_val_ndcg:.5f}) for final eval")
        for param, state in zip([m for m in model if m is not None and hasattr(m, 'state_dict')], best_model_state):
            param.load_state_dict(state)

    # --- Final evaluation on all test splits ---
    print("\n" + "=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)

    test_results = {}

    # Determine which graph to use for final test report
    test_splits = []
    if has_test:
        test_splits.append(('IID Test', datasets['test']))
    if has_iid:
        test_splits.append(('IID Test', datasets['iid_test']))
    if has_ood:
        test_splits.append(('OOD Test', datasets['ood_test']))

    for split_name, split_graph in test_splits:
        print(f"\n--- {split_name} (with LightGCN) ---")
        measure, _ = evaluate(split_graph, epoch if 'epoch' in dir() else 0,
                             model, device, [], num_user, num_item, causal_ema)
        test_results[split_name] = measure
        torch.cuda.empty_cache()

        # --- Diagnostic: evaluate WITHOUT LightGCN ---
        if args.diagnostic:
            print(f"\n--- {split_name} (NO LightGCN, raw diffusion dot product) ---")
            _, emb_stats = evaluate(split_graph, epoch if 'epoch' in dir() else 0,
                                    model, device, [], num_user, num_item, causal_ema,
                                    skip_lightgcn=True, verbose=True)
            if emb_stats:
                print(f"  Embedding stats: user_mean={emb_stats['user_mean']:.6f} "
                      f"item_mean={emb_stats['item_mean']:.6f} "
                      f"cos_mean={emb_stats['cos_mean']:.6f} "
                      f"cos_std={emb_stats['cos_std']:.6f}")

    # Print best validation result
    if best_val_measure is not None:
        print('\nBest validation result:')
        print(''.join(best_val_measure))
    elif bestPerformance:
        print('\nBest result of %s:\n%s' % ('causal', ''.join(measure_result[bestPerformance[0] - 1])))
    else:
        print('\nBest result: no evaluation performed')


def run_epoch(models, optimizers, feats, edge_index, train_graph, norm, weight_tensor, device, epoch,
              user_item_train_inter, num_user, num_item, causal_ema, train_graph_eval,
              edge_score_provider=None):
    del train_graph_eval
    (vgae_model, diffusion_model, mlp_model, generator, env_infer_model,
     semantic_extractor, sem_proj, _edge_prov) = models
    if edge_score_provider is None and _edge_prov is not None:
        edge_score_provider = _edge_prov
    mlp_model.train()

    use_llm = args.use_llm_anchors
    use_old_sem = not args.no_semantic and not use_llm

    if use_old_sem and semantic_extractor is not None:
        semantic_extractor.train()

    pretrain_loss, total_rec_loss = 0.0, 0.0

    # --- 0. Get semantic anchor ---
    if use_llm:
        # Phase 2: Fixed LLM anchors (independent of graph perturbations)
        z_sem_proj = semantic_extractor()  # [N, anchor_proj_dim]
        z_sem_raw = semantic_extractor.get_raw_anchors()  # [N, semantic_dim]
        causal_weights = None
        z_sem_baseline = None
    elif use_old_sem:
        causal_weights = causal_ema.get().to(device)
        z_sem_baseline = semantic_extractor(feats, edge_index, causal_weights)
        z_sem_raw = None
        z_sem_proj = None
    else:
        causal_weights = None
        z_sem_baseline = None
        z_sem_raw = None
        z_sem_proj = None

    train_src, train_dst = train_graph.edges()
    train_src = train_src.to(device)
    train_dst = train_dst.to(device)

    generator.reset_parameters()
    for m in range(1):
        Loss, Log_p, Entropy = [], 0, 0
        L_sem_cons_accum = 0.0
        edge_prior_accum = 0.0
        z_list = []

        for k in range(args.num_envs):
            # Generator with optional LLM edge score guidance
            if use_llm and edge_score_provider is not None:
                dge_index, log_p, entropy, edge_prior = generator(
                    feats.shape[0], 5, k, edge_index,
                    edge_score_provider=edge_score_provider,
                    num_users=num_user,
                    prior_strength=args.generator_prior_strength
                )
                edge_prior_accum += edge_prior
            else:
                dge_index, log_p, entropy, _edge_prior = generator(
                    feats.shape[0], 5, k, edge_index
                )
            gc.collect()
            torch.cuda.empty_cache()

            # --- 1. Semantic anchor for this environment ---
            if use_llm:
                # Fixed anchors: same regardless of perturbed graph
                z_sem_k_proj = z_sem_proj
            elif use_old_sem:
                z_sem_k = semantic_extractor(feats, dge_index, causal_weights)
                z_sem_k_proj = sem_proj(z_sem_k)
                L_sem_cons_accum += F.mse_loss(z_sem_k, z_sem_baseline)

            # --- 2. VGAE encode ---
            batch_latent = vgae_model.encoder(feats, dge_index)
            if use_old_sem or use_llm:
                z_list.append(batch_latent.detach())

            # --- 3. Environment inference ---
            recon, mu, log_std = env_infer_model(batch_latent)
            kl_div = env_infer_model.kl_divergence(mu, log_std)
            infer_loss = evae_loss(recon, log_std, kl_div)
            env_embeddings = env_infer_model.decode(batch_latent)

            # --- 4. Combined condition ---
            if use_llm:
                condition = torch.cat([env_embeddings, z_sem_k_proj], dim=-1)
            elif use_old_sem:
                condition = torch.cat([env_embeddings, z_sem_k_proj], dim=-1)
            else:
                condition = env_embeddings

            # --- 5. Diffusion training ---
            terms = diffusion_model.training_losses(mlp_model, batch_latent, condition, args.reweight)
            elbo = terms["loss"].mean()
            pred_xstart = terms["pred_xstart"]
            torch.cuda.empty_cache()

            # --- 6. VGAE loss ---
            vgae_loss = compute_vgae_loss_sampled(
                pred_xstart,
                (train_src, train_dst),
                vgae_model,
                neg_ratio=1.0,
            )
            torch.cuda.empty_cache()

            loss = adjust_loss(args.reweight, elbo, vgae_loss, infer_loss)

            # --- 7. Semantic consistency loss ---
            if use_llm:
                # Phase 2: align diffusion output with projected LLM anchors (both 8-dim)
                sem_loss = l_sem_cons_v2(pred_xstart, z_sem_proj)
                loss = loss + args.lambda_sem_cons * sem_loss
            elif use_old_sem:
                loss = loss + args.lambda_sem * L_sem_cons_accum / (k + 1)

            Loss.append(loss.view(-1))
            Log_p += log_p
            Entropy += entropy
            torch.cuda.empty_cache()

        # --- 8. Causal invariance loss ---
        Var, Mean = torch.var_mean(torch.cat(Loss, dim=0))
        if Var is None:
            Var = 0
        outer_loss = Var + Mean * compute_beta(epoch, args.epochs)

        pretrain_loss += outer_loss.item()

        handle_gradient_step(optimizers, outer_loss, Log_p, Entropy, m, Var,
                             edge_prior_accum if use_llm else None)

        torch.cuda.empty_cache()

        # --- 9. Update EMA causal weights (only for old learned mode) ---
        if use_old_sem:
            new_weights = compute_causal_weights(z_list, temperature=args.causal_temperature)
            causal_ema.update(new_weights)

    # --- LGCN training (unchanged) ---
    all_embeddings = generate_embeddings(
        models, feats, edge_index, 1, device, causal_ema)
    user_embeddings = all_embeddings[:num_user]
    item_embeddings = all_embeddings[num_user:]

    ui_adj = generate_interaction_matrix_from_dgl(train_graph, num_user, num_item)
    norm_adj = normalize_graph_mat(ui_adj)

    model = LGCN_Encoder(num_user, 3, norm_adj, user_embeddings, item_embeddings)
    rec_model = model.to(device)
    optimizer = torch.optim.Adam(rec_model.parameters(), lr=0.001)

    dataset = UserItemDataset(user_item_train_inter)
    dataloader = DataLoader(dataset, batch_size=512, shuffle=True)
    for batch_idx, batch in enumerate(dataloader):
        user_id, pos_item_id, neg_item_id = [x.to(device) for x in batch]
        all_embeddings = rec_model().to(device)

        user_embedding = all_embeddings[user_id]
        pos_item_embedding = all_embeddings[pos_item_id]
        neg_item_embedding = all_embeddings[neg_item_id]

        rec_loss = bpr_loss(user_embedding, pos_item_embedding, neg_item_embedding) + \
                   l2_reg_loss(1e-3, user_embedding, pos_item_embedding, neg_item_embedding)
        optimizer.zero_grad()
        rec_loss.backward()
        optimizer.step()

        total_rec_loss += rec_loss.item()
        del all_embeddings, user_embedding, pos_item_embedding, neg_item_embedding, rec_loss

        torch.cuda.empty_cache()
        if batch_idx % 50 == 0:
            gc.collect()

    return pretrain_loss, total_rec_loss


def evaluate(eval_graph, epoch, models, device, bestPerformance, num_user, item_user, causal_ema,
              skip_lightgcn=False, verbose=False):
    feats, _, edge_index, _ = prepare_data(eval_graph, device)
    all_embeddings = generate_embeddings(models, feats, edge_index, 1, device, causal_ema)
    user_embeddings = all_embeddings[:num_user]
    item_embeddings = all_embeddings[num_user:]

    # --- Diagnostic: embedding statistics ---
    emb_stats = None
    if verbose:
        u_mean = user_embeddings.mean().item()
        i_mean = item_embeddings.mean().item()
        # Sample cosine similarity (avoid OOM for large matrices)
        n_sample = min(1000, num_user, item_embeddings.shape[0])
        u_sample = user_embeddings[:n_sample]
        i_sample = item_embeddings[:n_sample]
        u_norm = torch.nn.functional.normalize(u_sample, p=2, dim=-1)
        i_norm = torch.nn.functional.normalize(i_sample, p=2, dim=-1)
        cos_mat = torch.mm(u_norm, i_norm.t())
        cos_mean = cos_mat.mean().item()
        cos_std = cos_mat.std().item()
        emb_stats = {'user_mean': u_mean, 'item_mean': i_mean,
                     'cos_mean': cos_mean, 'cos_std': cos_std}

    if skip_lightgcn:
        # Direct dot product without LightGCN propagation
        scores = torch.matmul(user_embeddings, item_embeddings.t())
    else:
        ui_adj = generate_interaction_matrix_from_dgl(eval_graph, num_user, item_user)
        norm_adj = normalize_graph_mat(ui_adj)
        del ui_adj
        model = LGCN_Encoder(num_user, 3, norm_adj, user_embeddings, item_embeddings)
        rec_model = model.to(device)

        with torch.no_grad():
            all_embeddings = rec_model().to(device)
            user_embeddings = all_embeddings[:num_user]
            item_embeddings = all_embeddings[num_user:]

        scores = torch.matmul(user_embeddings, item_embeddings.t())
        del model, rec_model, all_embeddings

    origin_inter, user_set = get_origin_user_interaction_list(eval_graph)
    rec_dict = get_rec_list(user_set, scores.cpu(), num_user, top_k=100)

    gc.collect()
    torch.cuda.empty_cache()

    measure = ranking_evaluation(origin_inter, rec_dict, [10, 20])
    measure_index = measure.index('Top 20\n')
    measure_input = measure[measure_index:]
    best_epoch = fast_evaluation(epoch, measure_input, bestPerformance)

    if verbose:
        return measure, emb_stats
    return measure, best_epoch


def handle_gradient_step(optimizers, outer_loss, Log_p, Entropy, m, Var, edge_prior_loss=None):
    if args.no_semantic:
        optimizer1, optimizer2, optimizer3, optimizer4 = optimizers
    elif args.use_llm_anchors:
        optimizer1, optimizer2, optimizer3, optimizer4, optimizer5 = optimizers
    else:
        optimizer1, optimizer2, optimizer3, optimizer4, optimizer5, optimizer6 = optimizers
    optimizer1.zero_grad()
    optimizer2.zero_grad()
    optimizer3.zero_grad()
    optimizer4.zero_grad()
    if not args.no_semantic:
        optimizer5.zero_grad()
    if not args.no_semantic and not args.use_llm_anchors:
        optimizer6.zero_grad()
    print(outer_loss)
    if m == 0:
        outer_loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer1.param_groups[0]['params'], 1.0)
        torch.nn.utils.clip_grad_norm_(optimizer2.param_groups[0]['params'], 1.0)
        torch.nn.utils.clip_grad_norm_(optimizer4.param_groups[0]['params'], 1.0)
        if not args.no_semantic:
            torch.nn.utils.clip_grad_norm_(optimizer5.param_groups[0]['params'], 1.0)
            if not args.use_llm_anchors:
                torch.nn.utils.clip_grad_norm_(optimizer6.param_groups[0]['params'], 1.0)
        optimizer1.step()
        optimizer2.step()
        optimizer4.step()
        if not args.no_semantic:
            optimizer5.step()
            if not args.use_llm_anchors:
                optimizer6.step()
    reward = Var.detach()
    inner_loss = - reward * Log_p - 0.05 * Entropy
    if edge_prior_loss is not None:
        inner_loss = inner_loss + 0.1 * edge_prior_loss
    inner_loss = inner_loss.mean()
    inner_loss.backward()
    torch.nn.utils.clip_grad_norm_(optimizer3.param_groups[0]['params'], 1.0)
    optimizer3.step()


def generate_embeddings(models, features, edge_index, num_samples, device, causal_ema):
    (vgae_model, diffusion_model, mlp_model, generator, env_infer,
     semantic_extractor, sem_proj, _edge_prov) = models
    features = features.to(device)
    edge_index = edge_index.to(device)
    vgae_model = vgae_model.to(device)
    mlp_model = mlp_model.to(device)
    env_infer = env_infer.to(device)

    use_llm = args.use_llm_anchors
    use_old_sem = not args.no_semantic and not use_llm

    if use_llm:
        # Phase 2: Fixed anchors, no graph dependency
        semantic_extractor = semantic_extractor.to(device)
        z_sem_proj = semantic_extractor()  # precomputed fixed anchors
    elif use_old_sem:
        semantic_extractor = semantic_extractor.to(device)
        sem_proj = sem_proj.to(device)
        causal_weights = causal_ema.get().to(device)
        z_semantic = semantic_extractor(features, edge_index, causal_weights)
        z_sem_proj = sem_proj(z_semantic)

    embeddings_list = []

    with torch.no_grad():
        for _ in range(num_samples):
            z = vgae_model.encoder(features, edge_index)
            env_embeddings = env_infer.decode(z)
            if use_llm or use_old_sem:
                condition = torch.cat([env_embeddings, z_sem_proj], dim=-1)
            else:
                condition = env_embeddings
            diffused_z = diffusion_model.p_sample(mlp_model, z, condition, args.sampling_steps,
                                                  args.sampling_noise)
            embeddings_list.append(diffused_z)

    final_embeddings = torch.mean(torch.stack(embeddings_list), dim=0)

    return final_embeddings


def seed_it(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    torch.manual_seed(seed)


if __name__ == '__main__':
    print("Start model training!")
    start_time = time.time()
    seed_it(1024)
    device = setup_device()

    # loading data
    datasets = load_datasets(args.dataset)
    train_graph = datasets['train']
    feats, adj_orig, edge_index, num_nodes = prepare_data(train_graph, device)
    indim = feats.shape[-1]
    latent_size = args.emd_size
    mlp_out_dims = eval(args.mlp_dims) + [latent_size]
    mlp_in_dims = mlp_out_dims[::-1]
    models = initialize_models(datasets['train'].number_of_nodes(), device, indim, mlp_in_dims, mlp_out_dims)
    optimizers = setup_optimizers(models)

    # Set LLM paths if not specified
    if args.use_llm_anchors and args.llm_anchor_path is None:
        args.llm_anchor_path = f"./dataset/{args.dataset}/llm_semantic_anchors.pt"
    if args.use_llm_anchors and args.llm_edge_score_path is None:
        args.llm_edge_score_path = f"./dataset/{args.dataset}/llm_edge_scores.npz"

    user_item_train_inter, num_users, _ = get_user_item_matrix(train_graph)
    num_items = datasets['train'].number_of_nodes() - num_users
    print(f"Total items (all splits): {num_items}")
    train_model(models, optimizers, device, datasets, user_item_train_inter, num_users, num_items)
    end_time = time.time()
    run_time = strftime("%H:%M:%S", gmtime(end_time - start_time))
    print("total time cost：{0}".format(run_time))
