import configargparse


def config_parser():

    parser = configargparse.ArgumentParser()
    parser.add_argument('--config', is_config_file=True,
                        help='config file path')
    parser.add_argument("--expname", type=str,
                        help='experiment name')
    parser.add_argument("--basedir", type=str, default='./logs/',
                        help='where to store ckpts and logs')
    parser.add_argument("--datadir", type=str, default='./data/llff/fern',
                        help='input data directory')

    # training options
    parser.add_argument("--netdepth", type=int, default=8,
                        help='layers in network')
    parser.add_argument("--netwidth", type=int, default=256,
                        help='channels per layer')
    parser.add_argument("--netdepth_fine", type=int, default=8,
                        help='layers in fine network')
    parser.add_argument("--netwidth_fine", type=int, default=256,
                        help='channels per layer in fine network')
    parser.add_argument("--N_rand", type=int, default=32*32*4,
                        help='batch size (number of random rays per gradient step)')
    parser.add_argument("--seed", type=int, default=0,
                        help='training random seed for Python, NumPy and PyTorch')
    parser.add_argument("--lrate", type=float, default=5e-4,
                        help='learning rate')
    parser.add_argument("--lrate_decay", type=int, default=250,
                        help='exponential learning rate decay (in 1000 steps)')
    parser.add_argument("--chunk", type=int, default=1024*32,
                        help='number of rays processed in parallel, decrease if running out of memory')
    parser.add_argument("--netchunk", type=int, default=1024*64,
                        help='number of pts sent through network in parallel, decrease if running out of memory')
    parser.add_argument("--no_batching", action='store_true',
                        help='only take random rays from 1 image at a time')
    parser.add_argument("--no_reload", action='store_true',
                        help='do not reload weights from saved ckpt')
    parser.add_argument("--ft_path", type=str, default=None,
                        help='specific weights npy file to reload for coarse network')

    # rendering options
    parser.add_argument("--N_samples", type=int, default=64,
                        help='number of coarse samples per ray')
    parser.add_argument("--N_importance", type=int, default=0,
                        help='number of additional fine samples per ray')
    parser.add_argument("--perturb", type=float, default=1.,
                        help='set to 0. for no jitter, 1. for jitter')
    parser.add_argument("--use_viewdirs", action='store_true',
                        help='use full 5D input instead of 3D')
    parser.add_argument("--i_embed", type=int, default=0,
                        help='set 0 for default positional encoding, -1 for none')
    parser.add_argument("--multires", type=int, default=10,
                        help='log2 of max freq for positional encoding (3D location)')
    parser.add_argument("--multires_views", type=int, default=4,
                        help='log2 of max freq for positional encoding (2D direction)')
    parser.add_argument("--raw_noise_std", type=float, default=0.,
                        help='std dev of noise added to regularize sigma_a output, 1e0 recommended')

    parser.add_argument("--render_only", action='store_true',
                        help='do not optimize, reload weights and render out render_poses path')
    parser.add_argument("--render_test", action='store_true',
                        help='render the test set instead of render_poses path')
    parser.add_argument("--render_factor", type=int, default=0,
                        help='downsampling factor to speed up rendering, set 4 or 8 for fast preview')

    # training options
    parser.add_argument("--precrop_iters", type=int, default=0,
                        help='number of steps to train on central crops')
    parser.add_argument("--precrop_frac", type=float,
                        default=.5, help='fraction of img taken for central crops')

    parser.add_argument("--n_epoch", type=int, default=12, help='number of total epoch')
    parser.add_argument("--init_level", type=int, default=3, help='init quadtree subdivide level, block number is 4^level.')
    parser.add_argument("--init_tree_mse_thres", type=float, default=0.0,
                        help='image-variance threshold for the initial quadtree; 0 keeps the original uniform initialization.')
    parser.add_argument("--prune_after_epoch", type=int, default=0,
                        help='after this warmup epoch, prune a full initial quadtree using accumulated rendering loss; 0 disables pruning.')
    parser.add_argument("--prune_loss_thres", type=float, default=0.015,
                        help='subtrees with warmup mean RGB rendering L1 loss below this value are pruned.')
    parser.add_argument("--multi_cue_prune", action='store_true',
                        help='use warmup loss, image texture and alpha foreground priors for pruning.')
    parser.add_argument("--prune_loss_weight", type=float, default=1.0,
                        help='weight of warmup rendering loss in multi-cue pruning.')
    parser.add_argument("--prune_stability_weight", type=float, default=0.0,
                        help='weight of warmup leaf loss standard deviation in stability-aware pruning; 0 keeps mean-loss pruning.')
    parser.add_argument("--prune_texture_weight", type=float, default=0.5,
                        help='weight of normalized local texture prior in multi-cue pruning.')
    parser.add_argument("--prune_alpha_weight", type=float, default=0.5,
                        help='weight of normalized alpha foreground prior in multi-cue pruning.')
    parser.add_argument("--texture_prune_protect", action='store_true',
                        help='do not merge high-texture subtrees during warmup pruning or dynamic pruning.')
    parser.add_argument("--texture_prune_protect_thres", type=float, default=0.05,
                        help='texture threshold for texture_prune_protect.')
    parser.add_argument("--texture_prune_percentile", type=float, default=90.0,
                        help='percentile of local texture response used by texture_prune_protect.')
    parser.add_argument("--coarse_ray_ratio", type=float, default=0.0,
                        help='area-proportional ray ratio kept for pruned coarse leaves; 0 uses only the coarse minimum.')
    parser.add_argument("--adaptive_coarse_ratio", action='store_true',
                        help='assign pruned coarse-leaf ray ratios from warmup rendering loss.')
    parser.add_argument("--coarse_ray_ratio_min", type=float, default=0.05,
                        help='minimum adaptive coarse-leaf area-proportional ray ratio.')
    parser.add_argument("--coarse_ray_ratio_max", type=float, default=0.20,
                        help='maximum adaptive coarse-leaf area-proportional ray ratio.')
    parser.add_argument("--coarse_min_rays", type=int, default=10,
                        help='minimum rays sampled from each pruned coarse leaf.')
    parser.add_argument("--prune_final_refine", action='store_true',
                        help='use the original full-ray final epoch after warmup pruning to recover global detail.')
    parser.add_argument("--dynamic_tree_update", action='store_true',
                        help='after a stable warmup, update quadtrees every epoch by splitting high-loss coarse leaves and merging low-loss subtrees.')
    parser.add_argument("--dynamic_update_after_epoch", type=int, default=3,
                        help='first epoch whose accumulated losses are used for dynamic tree update; the update happens at the end of that epoch.')
    parser.add_argument("--dynamic_update_every", type=int, default=1,
                        help='update quadtrees every N epochs after dynamic_update_after_epoch; 1 keeps the previous per-epoch behavior.')
    parser.add_argument("--dynamic_merge_loss_thres", type=float, default=0.005,
                        help='merge subtrees whose epoch mean rendering L1 loss is below this threshold during dynamic tree update.')
    parser.add_argument("--dynamic_split_only", action='store_true',
                        help='during dynamic tree update, only split high-loss coarse leaves and skip low-loss subtree merging.')
    parser.add_argument("--dynamic_split_loss_thres", type=float, default=0.015,
                        help='split coarse leaves whose epoch mean rendering L1 loss is above this threshold during dynamic tree update.')
    parser.add_argument("--dynamic_split_metric", type=str, default='mean',
                        choices=['mean', 'mean_std', 'max'],
                        help='loss statistic used to split coarse leaves during dynamic tree update.')
    parser.add_argument("--dynamic_split_std_weight", type=float, default=1.0,
                        help='std weight used when dynamic_split_metric=mean_std.')
    parser.add_argument("--dynamic_texture_guided_split", action='store_true',
                        help='also split medium-loss coarse leaves when their image texture score is high.')
    parser.add_argument("--dynamic_texture_only_split", action='store_true',
                        help='with dynamic_texture_guided_split, split high-texture coarse leaves even when their rendering loss is below dynamic_split_low_loss_thres.')
    parser.add_argument("--dynamic_protect_texture_recovered", action='store_true',
                        help='prevent later dynamic merging from collapsing leaves recovered by texture-guided splitting.')
    parser.add_argument("--dynamic_split_low_loss_thres", type=float, default=0.010,
                        help='lower loss threshold used with dynamic texture-guided splitting.')
    parser.add_argument("--dynamic_texture_thres", type=float, default=0.30,
                        help='texture threshold used with dynamic texture-guided splitting.')
    parser.add_argument("--dynamic_texture_percentile", type=float, default=90.0,
                        help='percentile of local texture response used for dynamic texture guidance; 50 approximates median, 90/95 emphasize edges.')
    parser.add_argument("--texture_coarse_ray_boost", type=float, default=0.0,
                        help='increase residual coarse-leaf ray ratio according to stored texture score; 0 disables texture-weighted residual sampling.')
    parser.add_argument("--texture_coarse_ray_ratio_max", type=float, default=0.40,
                        help='maximum coarse-leaf ray ratio after texture_coarse_ray_boost is applied.')
    parser.add_argument("--texture_edge_sampling", action='store_true',
                        help='sample part of the rays inside high-texture leaves according to local edge response.')
    parser.add_argument("--texture_edge_after_epoch", type=int, default=1,
                        help='first epoch that enables texture_edge_sampling; use prune_after_epoch+1 to keep warmup random.')
    parser.add_argument("--texture_edge_coarse_only", action='store_true',
                        help='apply texture_edge_sampling only to pruned coarse leaves.')
    parser.add_argument("--edge_sample_ratio", type=float, default=0.30,
                        help='fraction of rays sampled by edge response in high-texture leaves.')
    parser.add_argument("--edge_texture_thres", type=float, default=0.05,
                        help='texture score threshold for enabling edge-guided in-leaf ray sampling.')
    parser.add_argument("--edge_texture_percentile", type=float, default=90.0,
                        help='percentile of local texture response used to decide whether a leaf is edge-rich.')
    parser.add_argument("--dynamic_split_max_depth", type=int, default=1,
                        help='maximum number of one-level splits applied to each high-loss coarse leaf per dynamic update.')
    parser.add_argument("--quadtree_l0_sampler", action='store_true',
                        help='enable quadtree-state-aware L0-style PDF sharpening for NeRF hierarchical sampling.')
    parser.add_argument("--l0_mix_deep", type=float, default=0.15,
                        help='L0-style PDF mix ratio for full-depth fine leaves.')
    parser.add_argument("--l0_mix_coarse", type=float, default=0.50,
                        help='L0-style PDF mix ratio for pruned coarse leaves.')
    parser.add_argument("--l0_mix_high_loss", type=float, default=0.75,
                        help='L0-style PDF mix ratio for leaves whose stored loss is above l0_loss_thres.')
    parser.add_argument("--l0_loss_thres", type=float, default=0.001,
                        help='stored leaf loss threshold for using l0_mix_high_loss; <=0 disables high-loss boosting.')
    parser.add_argument("--l0_sharpness", type=float, default=2.0,
                        help='exponent used to sharpen the coarse NeRF PDF when quadtree_l0_sampler is enabled.')
    parser.add_argument("--l0_uniform_floor", type=float, default=0.05,
                        help='uniform PDF floor mixed into L0-style sampling to avoid over-concentrating all samples.')
    parser.add_argument("--rays_downscale", type=int, default=1)
    parser.add_argument("--subdivide_every", type=int, default=1, help='subdivide quadtrees every x epochs')
    parser.add_argument("--subdivide_thres", type=float, default=0.015)
    parser.add_argument("--randSamp_perc", type=float, default=0.5)
    parser.add_argument("--dset_name", type=str, default='Truck')
    parser.add_argument("--end_rand", type=int, default=11, help='start to add color sampling from this epoch')
    parser.add_argument("--profile_runtime", action='store_true',
                        help='synchronize CUDA and record detailed per-epoch runtime breakdown in quadtree_stats.csv')


    # dataset options
    parser.add_argument("--dataset_type", type=str, default='llff',
                        help='options: llff / blender / deepvoxels')
    parser.add_argument("--testskip", type=int, default=8,
                        help='will load 1/N images from test/val sets, useful for large datasets like deepvoxels')

    ## deepvoxels flags
    parser.add_argument("--shape", type=str, default='greek',
                        help='options : armchair / cube / greek / vase')

    ## blender flags
    parser.add_argument("--white_bkgd", action='store_true',
                        help='set to render synthetic data on a white bkgd (always use for dvoxels)')
    parser.add_argument("--half_res", action='store_true',
                        help='load blender synthetic data at 400x400 instead of 800x800')

    ## llff flags
    parser.add_argument("--factor", type=int, default=8,
                        help='downsample factor for LLFF images')
    parser.add_argument("--no_ndc", action='store_true',
                        help='do not use normalized device coordinates (set for non-forward facing scenes)')
    parser.add_argument("--lindisp", action='store_true',
                        help='sampling linearly in disparity rather than depth')
    parser.add_argument("--spherify", action='store_true',
                        help='set for spherical 360 scenes')
    parser.add_argument("--llffhold", type=int, default=8,
                        help='will take every 1/N images as LLFF test set, paper uses 8')

    # logging/saving options
    parser.add_argument("--i_print",   type=int, default=100,
                        help='frequency of console printout and metric loggin')
    parser.add_argument("--i_img",     type=int, default=500,
                        help='frequency of tensorboard image logging')
    parser.add_argument("--i_weights", type=int, default=10000,
                        help='frequency of weight ckpt saving')
    parser.add_argument("--i_testset", type=int, default=50000,
                        help='frequency of testset saving')
    parser.add_argument("--i_video",   type=int, default=50000,
                        help='frequency of render_poses video saving')

    return parser
