import argparse
parser = argparse.ArgumentParser(description='Variant Graph Autoencoder')
parser.add_argument('--lr2', type=float, default=0.1, help='learning rate for MLP')
parser.add_argument('--wd2', type=float, default=0.0, help='weight decay for MLP')

parser.add_argument('--learning_rate', type=float, default=0.1, help='Initial learning rate.')
parser.add_argument('--epochs', '-e', type=int, default=25, help='Number of epochs to train.')
parser.add_argument('--hidden1', '-h1', type=int, default=8, help='Number of units in hidden layer 1.')
parser.add_argument('--hidden2', '-h2', type=int, default=8, help='Number of units in hidden layer 2.')
parser.add_argument('--dataset', '-d', type=str, default='yelp2018', help='Dataset string.')
parser.add_argument('--gpu_id', type=int, default=0, help='GPU id to use.')
parser.add_argument('--emd_size', type=int, default=8, help='the dims size')

# params for the MLP
parser.add_argument('--time_type', type=str, default='cat', help='cat or add')
parser.add_argument('--mlp_dims', type=str, default='[8]', help='the dims for the DNN')
parser.add_argument('--norm', type=bool, default=False, help='Normalize the input or not')
parser.add_argument('--emb_size', type=int, default=10, help='timestep embedding size')
parser.add_argument('--mlp_act_func', type=str, default='tanh', help='the activation function for MLP')
parser.add_argument('--optimizer2', type=str, default='AdamW',
                    help='optimizer for MLP: Adam, AdamW, SGD, Adagrad, Momentum')

# params for diffusion
parser.add_argument('--mean_type', type=str, default='x0', help='MeanType for diffusion: x0, eps')
parser.add_argument('--steps', type=int, default=100, help='diffusion steps')
parser.add_argument('--noise_schedule', type=str, default='linear-var', help='the schedule for noise generating')
parser.add_argument('--noise_scale', type=float, default=0.1, help='noise scale for noise generating')
parser.add_argument('--noise_min', type=float, default=0.01)
parser.add_argument('--noise_max', type=float, default=0.09)
parser.add_argument('--sampling_noise', type=bool, default=False, help='sampling with noise or not')
parser.add_argument('--sampling_steps', type=int, default=100, help='steps for sampling/denoising')
parser.add_argument('--reweight', type=bool, default=True, help='assign different weight to different timestep or not')

# params for semantic anchor guidance (original learned GCN)
parser.add_argument('--semantic_dim', type=int, default=32, help='dimension of semantic anchor features')
parser.add_argument('--lambda_sem', type=float, default=0.05, help='weight for semantic consistency loss')
parser.add_argument('--ema_momentum', type=float, default=0.8, help='EMA momentum for causal weights')
parser.add_argument('--causal_temperature', type=float, default=1.0, help='temperature for causal weight computation')
parser.add_argument('--no_semantic', action='store_true', default=False, help='disable semantic anchor (baseline)')
parser.add_argument('--num_envs', type=int, default=2, help='number of perturbed environments (K) for causal invariance')
parser.add_argument('--gcn_layers', type=int, default=1, help='number of GCN layers in VGAE encoder (1 or 3)')
parser.add_argument('--generator_rank', type=int, default=64, help='rank of low-rank generator (B_k = U_k @ V_k^T)')

# params for Phase 2: LLM causal reasoning anchors (fixed, not learned)
parser.add_argument('--use_llm_anchors', action='store_true', default=False,
                    help='use fixed LLM causal reasoning anchors instead of learned GCN')
parser.add_argument('--llm_anchor_path', type=str, default=None,
                    help='path to llm_semantic_anchors.pt (default: ./dataset/<dataset>/llm_semantic_anchors.pt)')
parser.add_argument('--llm_edge_score_path', type=str, default=None,
                    help='path to llm_edge_scores.npz for LLM-guided Generator')
parser.add_argument('--generator_prior_strength', type=float, default=0.3,
                    help='LLM edge score prior strength in Generator [0,1]')
parser.add_argument('--lambda_sem_cons', type=float, default=0.1,
                    help='weight for L_sem_cons_v2 = MSE(E_inv, z_semantic)')
parser.add_argument('--anchor_proj_dim', type=int, default=8,
                    help='semantic anchor projection dimension (matches env_emb dim)')

# OOD evaluation & data split
parser.add_argument('--ood_type', type=str, default='popularity',
                    help='OOD split type: popularity, temporal, exposure')
parser.add_argument('--no_val', action='store_true', default=False,
                    help='disable validation (fall back to old train/test-only mode)')
parser.add_argument('--no_ood', action='store_true', default=False,
                    help='disable OOD test evaluation')
parser.add_argument('--patience', type=int, default=0,
                    help='early stopping patience epochs (0 = disabled)')
parser.add_argument('--val_interval', type=int, default=1,
                    help='validation interval in epochs')
parser.add_argument('--save_best', action='store_true', default=False,
                    help='save best model checkpoint based on validation performance')
parser.add_argument('--diagnostic', action='store_true', default=False,
                    help='enable diagnostic mode: skip LightGCN eval, per-epoch IID/OOD, embedding stats')
parser.add_argument('--diagnostic_epochs', type=int, default=5,
                    help='max epochs for diagnostic mode (default 5)')

args = parser.parse_args()