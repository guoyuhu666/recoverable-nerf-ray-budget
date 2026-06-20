# to run this scipt: use "CUDA_VISIBLE_DEVICES=1 python run_nerf.py --config configs/lego.txt --ft_path logs/paper_lego/011.tar (--render_only --render_test)"
# --render_test是指定用测试视图，不加该参数，改为环绕一圈渲染，后者无法计算测试指标，因为没有GT图片

# import pydevd_pycharm
# pydevd_pycharm.settrace('166.111.81.124', port=35353, stdoutToServer=True, stderrToServer=True)

import os, sys
import pickle

import numpy as np
import imageio
import json
import random
import time
import shutil
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm, trange

from run_nerf_helpers import *
from argument_parser import config_parser
from model import NeRF, ResUNet
from render import render_rays, render_path, render

from load_llff import load_llff_data
from load_deepvoxels import load_dv_data
from load_blender import load_blender_data
from load_LINEMOD import load_LINEMOD_data

from tree import QuadTreeManager, get_children
from image_process import ImageProcessor
from tree_utils import RaySampler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# np.random.seed(0)
DEBUG = False


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def batchify(fn, chunk):
    """Constructs a version of 'fn' that applies to smaller batches.
    """
    if chunk is None:
        return fn
    def ret(inputs):
        return torch.cat([fn(inputs[i:i+chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
    return ret


def run_network(inputs, viewdirs, fn, embed_fn, embeddirs_fn, netchunk=1024*64):
    """Prepares inputs and applies network 'fn'.
    """
    inputs_flat = torch.reshape(inputs, [-1, inputs.shape[-1]])
    embedded = embed_fn(inputs_flat)

    if viewdirs is not None:
        input_dirs = viewdirs[:,None].expand(inputs.shape)
        input_dirs_flat = torch.reshape(input_dirs, [-1, input_dirs.shape[-1]])
        embedded_dirs = embeddirs_fn(input_dirs_flat)
        embedded = torch.cat([embedded, embedded_dirs], -1)

    outputs_flat = batchify(fn, netchunk)(embedded)
    outputs = torch.reshape(outputs_flat, list(inputs.shape[:-1]) + [outputs_flat.shape[-1]])
    return outputs


def create_nerf(args):
    """Instantiate NeRF's MLP model.
    """
    gpu_num = torch.cuda.device_count()
    embed_fn, input_ch = get_embedder(args.multires, args.i_embed)

    input_ch_views = 0
    embeddirs_fn = None
    if args.use_viewdirs:
        embeddirs_fn, input_ch_views = get_embedder(args.multires_views, args.i_embed)
    output_ch = 5 if args.N_importance > 0 else 4
    skips = [4]
    model = NeRF(D=args.netdepth, W=args.netwidth,
                 input_ch=input_ch, output_ch=output_ch, skips=skips,
                 input_ch_views=input_ch_views, use_viewdirs=args.use_viewdirs).to(device)
    model = nn.DataParallel(model, device_ids=list(range(gpu_num)))
    grad_vars = list(model.parameters())

    model_fine = None
    if args.N_importance > 0:
        model_fine = NeRF(D=args.netdepth_fine, W=args.netwidth_fine,
                          input_ch=input_ch, output_ch=output_ch, skips=skips,
                          input_ch_views=input_ch_views, use_viewdirs=args.use_viewdirs).to(device)
        model_fine = nn.DataParallel(model_fine, device_ids=list(range(gpu_num)))
        grad_vars += list(model_fine.parameters())

    network_query_fn = lambda inputs, viewdirs, network_fn : run_network(inputs, viewdirs, network_fn,
                                                                embed_fn=embed_fn,
                                                                embeddirs_fn=embeddirs_fn,
                                                                netchunk=args.netchunk)

    # Create optimizer
    optimizer = torch.optim.Adam(params=grad_vars, lr=args.lrate, betas=(0.9, 0.999))

    start_epoch = 0
    start_iter = 0
    basedir = args.basedir
    expname = args.expname

    ##########################

    # Load checkpoints
    if args.ft_path is not None and args.ft_path!='None':
        ckpts = [args.ft_path]
    else:
        ckpts = [os.path.join(basedir, expname, f) for f in sorted(os.listdir(os.path.join(basedir, expname))) if 'tar' in f]

    print('Found ckpts', ckpts)
    if len(ckpts) > 0 and not args.no_reload:
        ckpt_path = ckpts[-1]
        print('Reloading from', ckpt_path)
        ckpt = torch.load(ckpt_path)

        start_epoch = ckpt['global_epoch']
        start_iter = ckpt['global_iter']
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        # Load model
        model.load_state_dict(ckpt['network_fn_state_dict'])
        if model_fine is not None:
            model_fine.load_state_dict(ckpt['network_fine_state_dict'])

    ##########################

    render_kwargs_train = {
        'network_query_fn' : network_query_fn,
        'perturb' : args.perturb,
        'N_importance' : args.N_importance,
        'network_fine' : model_fine,
        'N_samples' : args.N_samples,
        'network_fn' : model,
        'use_viewdirs' : args.use_viewdirs,
        'white_bkgd' : args.white_bkgd,
        'raw_noise_std' : args.raw_noise_std,
        'l0_sharpness' : args.l0_sharpness,
        'l0_uniform_floor' : args.l0_uniform_floor if args.quadtree_l0_sampler else 0.0,
    }

    # NDC only good for LLFF-style forward facing data
    if args.dataset_type != 'llff' or args.no_ndc:
        print('Not ndc!')
        render_kwargs_train['ndc'] = False
        render_kwargs_train['lindisp'] = args.lindisp

    render_kwargs_test = {k : render_kwargs_train[k] for k in render_kwargs_train}
    render_kwargs_test['perturb'] = False
    render_kwargs_test['raw_noise_std'] = 0.

    return render_kwargs_train, render_kwargs_test, start_epoch, start_iter, grad_vars, optimizer


def train():

    parser = config_parser()
    args = parser.parse_args()
    seed_everything(args.seed)
    print('Training seed: {}'.format(args.seed))
    alpha_images = None

    # Load data
    K = None
    if args.dataset_type == 'llff':
        images, poses, bds, render_poses, i_test = load_llff_data(args.datadir, args.factor,
                                                                  recenter=True, bd_factor=.75,
                                                                  spherify=args.spherify)
        hwf = poses[0,:3,-1]
        poses = poses[:,:3,:4]
        print('Loaded llff', images.shape, render_poses.shape, hwf, args.datadir)
        if not isinstance(i_test, list):
            i_test = [i_test]

        if args.llffhold > 0:
            print('Auto LLFF holdout,', args.llffhold)
            i_test = np.arange(images.shape[0])[::args.llffhold]

        i_val = i_test
        i_train = np.array([i for i in np.arange(int(images.shape[0])) if
                        (i not in i_test and i not in i_val)])

        print('DEFINING BOUNDS')
        if args.no_ndc:
            near = np.ndarray.min(bds) * .9
            far = np.ndarray.max(bds) * 1.
            
        else:
            near = 0.
            far = 1.
        print('NEAR FAR', near, far)

    elif args.dataset_type == 'blender':
        images, poses, render_poses, hwf, i_split = load_blender_data(args.datadir, args.half_res, args.testskip)
        print('Loaded blender', images.shape, render_poses.shape, hwf, args.datadir)
        i_train, i_val, i_test = i_split

        near = 2.
        far = 6.

        alpha_images = images[...,-1:]
        if args.white_bkgd:
            images = images[...,:3]*images[...,-1:] + (1.-images[...,-1:])
        else:
            images = images[...,:3]

    elif args.dataset_type == 'LINEMOD':
        images, poses, render_poses, hwf, K, i_split, near, far = load_LINEMOD_data(args.datadir, args.half_res, args.testskip)
        print(f'Loaded LINEMOD, images shape: {images.shape}, hwf: {hwf}, K: {K}')
        print(f'[CHECK HERE] near: {near}, far: {far}.')
        i_train, i_val, i_test = i_split

        alpha_images = images[...,-1:] if images.shape[-1] > 3 else None
        if args.white_bkgd:
            images = images[...,:3]*images[...,-1:] + (1.-images[...,-1:])
        else:
            images = images[...,:3]

    elif args.dataset_type == 'deepvoxels':

        images, poses, render_poses, hwf, i_split = load_dv_data(scene=args.shape,
                                                                 basedir=args.datadir,
                                                                 testskip=args.testskip)

        print('Loaded deepvoxels', images.shape, render_poses.shape, hwf, args.datadir)
        i_train, i_val, i_test = i_split

        hemi_R = np.mean(np.linalg.norm(poses[:,:3,-1], axis=-1))
        near = hemi_R-1.
        far = hemi_R+1.

    else:
        print('Unknown dataset type', args.dataset_type, 'exiting')
        return

    # Cast intrinsics to right types
    H, W, focal = hwf
    H, W = int(H), int(W)
    hwf = [H, W, focal]

    if K is None:
        K = np.array([
            [focal, 0, 0.5*W],
            [0, focal, 0.5*H],
            [0, 0, 1]
        ])

    if args.render_test:
        render_poses = np.array(poses[i_test])

    # Create log dir and copy the config file
    basedir = args.basedir
    expname = args.expname
    os.makedirs(os.path.join(basedir, expname), exist_ok=True)
    f = os.path.join(basedir, expname, 'args.txt')
    with open(f, 'w') as file:
        for arg in sorted(vars(args)):
            attr = getattr(args, arg)
            file.write('{} = {}\n'.format(arg, attr))
    if args.config is not None:
        f = os.path.join(basedir, expname, 'config.txt')
        with open(f, 'w') as file:
            file.write(open(args.config, 'r').read())
    shutil.copy('run_nerf.py', os.path.join(basedir, expname, 'run_nerf_frozen.py'))
    tree_stats_path = os.path.join(basedir, expname, 'quadtree_stats.csv')
    tree_stats_header = [
        'epoch',
        'seed',
        'prune_after_epoch',
        'prune_loss_thres',
        'multi_cue_prune',
        'prune_loss_weight',
        'prune_stability_weight',
        'prune_texture_weight',
        'prune_alpha_weight',
        'texture_prune_protect',
        'texture_prune_protect_thres',
        'texture_prune_percentile',
        'coarse_ray_ratio',
        'adaptive_coarse_ratio',
        'coarse_ray_ratio_min',
        'coarse_ray_ratio_max',
        'coarse_min_rays',
        'prune_final_refine',
        'dynamic_tree_update',
        'dynamic_update_after_epoch',
        'dynamic_update_every',
        'dynamic_merge_loss_thres',
        'dynamic_split_only',
        'dynamic_split_loss_thres',
        'dynamic_split_metric',
        'dynamic_split_std_weight',
        'dynamic_texture_guided_split',
        'dynamic_texture_only_split',
        'dynamic_protect_texture_recovered',
        'dynamic_split_low_loss_thres',
        'dynamic_texture_thres',
        'dynamic_texture_percentile',
        'texture_coarse_ray_boost',
        'texture_coarse_ray_ratio_max',
        'texture_edge_sampling',
        'texture_edge_after_epoch',
        'texture_edge_coarse_only',
        'edge_sample_ratio',
        'edge_texture_thres',
        'edge_texture_percentile',
        'dynamic_split_max_depth',
        'quadtree_l0_sampler',
        'l0_mix_deep',
        'l0_mix_coarse',
        'l0_mix_high_loss',
        'l0_loss_thres',
        'l0_sharpness',
        'l0_uniform_floor',
        'rays',
        'leaf_num',
        'deep_leaf_num',
        'coarse_leaf_num',
        'pruned',
        'dynamic_updated',
        'dynamic_split_added',
        'dynamic_pruned',
        'epoch_seconds',
        'train_rgb_mse',
        'train_rgb0_mse',
        'ray_list_generation_s',
        'data_shuffling_s',
        'l0_pdf_s',
        'network_optimization_s',
        'tensor_collect_concat_s',
        'error_accumulation_s',
        'tree_maintenance_s',
        'stats_csv_s',
        'checkpoint_io_s',
        'profile_cuda_sync',
    ]
    if not os.path.exists(tree_stats_path):
        with open(tree_stats_path, 'w', newline='') as file:
            csv.writer(file).writerow(tree_stats_header)

    # Create nerf model
    render_kwargs_train, render_kwargs_test, start_epoch, start_iter, grad_vars, optimizer = create_nerf(args)
    global_epoch = start_epoch
    global_iter = start_iter

    bds_dict = {
        'near' : near,
        'far' : far,
    }
    render_kwargs_train.update(bds_dict)
    render_kwargs_test.update(bds_dict)

    # Short circuit if only rendering out from trained model
    if args.render_only:
        # torch.set_default_tensor_type('torch.cuda.FloatTensor')
        print('RENDER ONLY')
        # Move testing data to GPU
        render_poses = torch.Tensor(render_poses).cuda()
        with torch.no_grad():
            if args.render_test:
                # render_test switches to test poses
                images = images[i_test]
            else:
                # Default is smoother render_poses path
                images = None

            testsavedir = os.path.join(basedir, expname, 'renderonly_{}_{:03d}'.format('test' if args.render_test else 'path', start_epoch))
            os.makedirs(testsavedir, exist_ok=True)
            print('test poses shape', render_poses.shape)

            rgbs, _ = render_path(render_poses, hwf, K, args.chunk, render_kwargs_test, gt_imgs=images, savedir=testsavedir, render_factor=args.render_factor)
            print('Done rendering', testsavedir)
            imageio.mimwrite(os.path.join(testsavedir, 'video.mp4'), to8b(rgbs), fps=30, quality=8)

            return

    # Prepare raybatch tensor if batching random rays
    N_rand = args.N_rand
    use_batching = not args.no_batching
    if use_batching:
        # For random ray batching
        print('get rays')
        rays = np.stack([get_rays_np(H, W, K, p) for p in poses[:,:3,:4]], 0) # [N, ro+rd, H, W, 3]
        print('done, concats')
        rays_rgb = np.concatenate([rays, images[:,None]], 1) # [N, ro+rd+rgb, H, W, 3]
        rays_rgb = np.transpose(rays_rgb, [0,2,3,1,4]) # [N, H, W, ro+rd+rgb, 3]
        rays_rgb = np.stack([rays_rgb[i] for i in i_train], 0) # train images only
        rays_rgb = np.reshape(rays_rgb, [-1,3,3]) # [(N-1)*H*W, ro+rd+rgb, 3]
        rays_rgb = rays_rgb.astype(np.float32)
        print('shuffle rays')
        np.random.shuffle(rays_rgb)

        print('done')
        i_batch = 0

    # Move training data to GPU
    if use_batching:
        images = torch.Tensor(images).to(device)
    poses = torch.Tensor(poses[i_train])
    images = torch.Tensor(images[i_train])
    if alpha_images is not None:
        alpha_images = torch.Tensor(alpha_images[i_train])
    if use_batching:
        rays_rgb = torch.Tensor(rays_rgb).to(device)


    N_iters = 200000 + 1
    print('Begin')
    if args.adaptive_coarse_ratio:
        print(
            'Adaptive coarse ratio: min={:.3f}, max={:.3f}'.format(
                args.coarse_ray_ratio_min,
                args.coarse_ray_ratio_max,
            )
        )
    if args.multi_cue_prune:
        print(
            'Multi-cue prune: loss_w={:.3f}, texture_w={:.3f}, alpha_w={:.3f}'.format(
                args.prune_loss_weight,
                args.prune_texture_weight,
                args.prune_alpha_weight,
            )
        )
    if args.texture_edge_sampling:
        print(
            'Texture edge sampling: after_epoch={}, coarse_only={}, ratio={:.3f}, p{:.1f} texture_thres={:.6f}'.format(
                args.texture_edge_after_epoch,
                int(args.texture_edge_coarse_only),
                args.edge_sample_ratio,
                args.edge_texture_percentile,
                args.edge_texture_thres,
            )
        )
    if args.dynamic_tree_update:
        print(
            'Dynamic tree update: start_epoch={}, every={} epoch(s), merge_thres={:.6f}, split_thres={:.6f}, split_metric={}, split_max_depth={}, split_only={}'.format(
                args.dynamic_update_after_epoch,
                max(args.dynamic_update_every, 1),
                args.dynamic_merge_loss_thres,
                args.dynamic_split_loss_thres,
                args.dynamic_split_metric,
                args.dynamic_split_max_depth,
                int(args.dynamic_split_only),
            )
        )
    print('TRAIN views are', i_train)
    print('TEST views are', i_test)
    print('VAL views are', i_val)

    def sync_profile_cuda():
        if args.profile_runtime and torch.cuda.is_available():
            torch.cuda.synchronize()

    # # test: a short training, use 1 image
    # images = images[:2, ...]
    # poses = poses[:2, ...]

    # tree manager
    treeManager = QuadTreeManager(
        H,
        W,
        K,
        images,
        poses,
        mseThres=args.init_tree_mse_thres,
        max_depth=args.init_level,
        alpha_images=alpha_images,
    )
    # 像加载模型一样，我们加载之前分割好的树
    tree_pkl_filename = os.path.join(args.basedir, args.expname, 'treeDivide_{:04d}.pkl'.format(global_epoch))
    if os.path.exists(tree_pkl_filename):
        with open(tree_pkl_filename, 'rb') as f:
            treeManager.quadTrees = pickle.load(f)
            treeManager.childrens = [get_children(treeManager.quadTrees[i].root) for i in range(treeManager.n_images)]
            treeManager.cur_level = global_epoch
            print("load '" + tree_pkl_filename + "'")

    # 计算max_level
    max_level = args.init_level
    i = 1
    while i <= args.n_epoch:
        # training...
        # subdivide
        if args.subdivide_every > 0 and i % args.subdivide_every == 0 and i < args.n_epoch-1:
            max_level += 1
        i += 1

    # raySampler = RaySampler(treeManager.images, treeManager.dirs, treeManager.origins, max_level=max_level)
    # time1 = time.time()
    # sample_ret = raySampler.pre_gen_rays_v3(down_scale=args.rays_downscale, rand_samp_prec=args.randSamp_perc,
    #                                         dset_name=args.dset_name)
    # time2 = time.time()
    # print('pre sampling rays costs {:.2f}s.'.format(time2 - time1))


    # 开始训练
    # 如果是从头开始训练：遵循nerf的方法，先从图片中间采一部分点来训一会儿
    if global_epoch == 0:
        print('Center Cropping for 500 iters...')
        time1 = time.time()
        rays_o = []
        rays_d = []
        target_rgb = []
        H = treeManager.h
        W = treeManager.w
        dH = H // 4
        dW = W // 4
        coords = torch.stack(
            torch.meshgrid(
                torch.linspace(H // 2 - dH, H // 2 + dH - 1, 2 * dH),
                torch.linspace(W // 2 - dW, W // 2 + dW - 1, 2 * dW)
            ), -1).reshape(-1, 2)
        randNum = min(int(N_rand * 500 / treeManager.n_images), coords.shape[0])
        select_inds = np.random.choice(coords.shape[0], size=[randNum], replace=False)  # (N_rand,)
        select_coords = coords[select_inds].long()  # (N_rand, 2)
        for i in range(treeManager.n_images):
            rays_o.append(treeManager.origins[i][select_coords[:, 0], select_coords[:, 1]])
            rays_d.append(treeManager.dirs[i][select_coords[:, 0], select_coords[:, 1]])
            target_rgb.append(treeManager.images[i][select_coords[:, 0], select_coords[:, 1]])
        rays_o = torch.cat(rays_o, 0)
        rays_d = torch.cat(rays_d, 0)
        target_rgb = torch.cat(target_rgb, 0)

        epoch_size = rays_o.shape[0]
        batch_size = N_rand
        batch_begin = 0
        batch_end = 0
        iter = 0
        while batch_end < epoch_size:
            batch_end = min(batch_begin + batch_size, epoch_size)
            batch_origins = rays_o[batch_begin: batch_end].to(device)
            batch_dirs = rays_d[batch_begin: batch_end].to(device)
            target_s = target_rgb[batch_begin: batch_end].to(device)
            batch_rays = torch.stack([batch_origins, batch_dirs], 0)
            #####  Core optimization loop  #####
            rgb, disp, acc, extras = render(H, W, K, chunk=args.chunk, rays=batch_rays, retraw=True, **render_kwargs_train)
            optimizer.zero_grad()
            img_loss = img2mse(rgb, target_s)
            loss = img_loss
            psnr = mse2psnr(img_loss.cpu())
            if 'rgb0' in extras:
                img_loss0 = img2mse(extras['rgb0'], target_s)
                loss = loss + img_loss0
                psnr0 = mse2psnr(img_loss0.cpu())
            loss.backward()
            optimizer.step()
            if iter % 50 == 0:
                print('{}//iter {}: coarse/loss {:.4f}, coarse/psnr {:.4f}, fine/loss {:.4f}, fine/psnr {:.4f}'
                  .format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                          iter, img_loss, psnr[0], img_loss0, psnr0[0]))
            iter += 1
            batch_begin = batch_end

        print('pre Center Cropping finished. cost time: {}s.'.format(time.time() - time1))



    for epoch_id in range(global_epoch+1, args.n_epoch+1):
        print('**********************************************')
        print('**********************************************')
        print('Epoch '+str(epoch_id))
        print('**********************************************')
        print('**********************************************')

        epoch_start_time = time.time()
        ray_generation_s = 0.0
        data_shuffling_s = 0.0
        l0_pdf_s = 0.0
        network_optimization_s = 0.0
        tensor_collect_concat_s = 0.0
        error_accumulation_s = 0.0
        tree_maintenance_s = 0.0
        stats_csv_s = 0.0
        checkpoint_io_s = 0.0
        print('generating rays... cur level='+str(treeManager.cur_level))
        ray_generation_start = time.time()
        # # 最后一轮：依旧全像素训
        use_final_full_rays = epoch_id == args.n_epoch and (
            (not args.dynamic_tree_update and args.prune_after_epoch <= 0) or args.prune_final_refine
        )
        if use_final_full_rays:
            print('last epoch: use all rays to train.')
            treeManager.epoch_size = treeManager.n_images * treeManager.h * treeManager.w
            rays_o, rays_d, target_rgb = treeManager.gen_rays_v3_multiThread(down_scale=1, prob=False, last_epoch=True)
        # elif epoch_id == 1:
        #     print('first epoch: use all rays to train.')
        #     # treeManager.epoch_size = treeManager.n_images * treeManager.h * treeManager.w
        #     rays_o, rays_d, target_rgb = treeManager.gen_rays_v3_multiThread(down_scale=1, prob=False, last_epoch=True)
        # elif epoch_id < 10:
        #     print('first 10 epoch: use all rays to train.')
        #     rays_o, rays_d, target_rgb = treeManager.gen_rays_v3_multiThread(down_scale=1, prob=False, last_epoch=True)
        else:
            # rays_o, rays_d, target_rgb = treeManager.gen_rays_v4(sample_ret, down_scale=1, debug=False)

            # print('after 10 epoch: use prob rays to train.')
            use_texture_edge_sampling = (
                args.texture_edge_sampling
                and epoch_id >= args.texture_edge_after_epoch
            )
            rays_o, rays_d, target_rgb = treeManager.gen_rays_v3_multiThread(
                down_scale=1,
                prob=False,
                randSamp_proc=args.randSamp_perc,
                last_epoch=False,
                coarse_ray_ratio=args.coarse_ray_ratio,
                coarse_min_rays=args.coarse_min_rays,
                adaptive_coarse_ratio=args.adaptive_coarse_ratio,
                coarse_ray_ratio_min=args.coarse_ray_ratio_min,
                coarse_ray_ratio_max=args.coarse_ray_ratio_max,
                texture_coarse_ray_boost=args.texture_coarse_ray_boost,
                texture_coarse_ray_ratio_max=args.texture_coarse_ray_ratio_max,
                texture_edge_sampling=use_texture_edge_sampling,
                texture_edge_coarse_only=args.texture_edge_coarse_only,
                edge_sample_ratio=args.edge_sample_ratio,
                edge_texture_thres=args.edge_texture_thres,
                edge_texture_percentile=args.edge_texture_percentile,
            )

            # rays_o, rays_d, target_rgb = treeManager.gen_rays_v3_multiThread(down_scale=1, prob=False, last_epoch=False)

        time2 = time.time()
        ray_generation_s = time2 - ray_generation_start
        print('ray-list generation costs {:.2f}s.'.format(ray_generation_s))
        print('training rays num: '+str(rays_o.shape[0]))

        l0_mix = None
        if args.quadtree_l0_sampler:
            l0_start = time.time()
            l0_mix = treeManager.get_l0_mix_for_sampled_rays(
                deep_mix=args.l0_mix_deep,
                coarse_mix=args.l0_mix_coarse,
                high_loss_mix=args.l0_mix_high_loss,
                loss_thres=args.l0_loss_thres,
            )
            l0_pdf_s = time.time() - l0_start
            print(
                'quadtree L0 sampler: mix mean={:.4f}, min={:.4f}, max={:.4f}, sharpness={:.2f}, uniform_floor={:.3f}'.format(
                    l0_mix.mean().item(),
                    l0_mix.min().item(),
                    l0_mix.max().item(),
                    args.l0_sharpness,
                    args.l0_uniform_floor,
                )
            )

        epoch_size = rays_o.shape[0]
        batch_size = N_rand
        batch_begin = 0
        batch_end = 0
        iter = 0

        # 收集一个epoch所有的gt和pred，用于该轮结束后调整四叉树用
        epoch_rgb_mse_sum = 0.0
        epoch_rgb0_mse_sum = 0.0
        epoch_loss_ray_num = 0
        epoch_rgb0_ray_num = 0
        rgb_gt_collect = []
        rgb_pred_collect = []
        while batch_end < epoch_size:
            batch_end = min(batch_begin + batch_size, epoch_size)
            batch_origins = rays_o[batch_begin: batch_end].to(device)
            batch_dirs = rays_d[batch_begin: batch_end].to(device)
            target_s = target_rgb[batch_begin: batch_end].to(device)

            batch_rays = torch.stack([batch_origins, batch_dirs], 0)
            render_extra_kwargs = {}
            if l0_mix is not None:
                render_extra_kwargs['l0_mix'] = l0_mix[batch_begin: batch_end].to(device)

            #####  Core optimization loop  #####
            sync_profile_cuda()
            network_start = time.time()
            rgb, disp, acc, extras = render(H, W, K, chunk=args.chunk, rays=batch_rays, retraw=True,
                                                    **render_kwargs_train, **render_extra_kwargs)

            optimizer.zero_grad()
            img_loss = img2mse(rgb, target_s)
            batch_ray_num = target_s.shape[0]
            epoch_rgb_mse_sum += img_loss.item() * batch_ray_num
            epoch_loss_ray_num += batch_ray_num
            trans = extras['raw'][...,-1]
            loss = img_loss
            psnr = mse2psnr(img_loss.cpu())

            if 'rgb0' in extras:
                img_loss0 = img2mse(extras['rgb0'], target_s)
                epoch_rgb0_mse_sum += img_loss0.item() * batch_ray_num
                epoch_rgb0_ray_num += batch_ray_num
                loss = loss + img_loss0
                psnr0 = mse2psnr(img_loss0.cpu())

            loss.backward()
            optimizer.step()
            sync_profile_cuda()
            network_optimization_s += time.time() - network_start

            # NOTE: IMPORTANT!
            ###   update learning rate   ###
            decay_rate = 0.1
            decay_steps = args.lrate_decay * 1000
            new_lrate = args.lrate * (decay_rate ** (global_iter / decay_steps))
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lrate
            ################################

            rgb_gt_collect.append(target_s.cpu().detach())
            rgb_pred_collect.append(rgb.cpu().detach())

            global_iter += 1
            if iter % 400 == 0:
                print('{}//iter {}: coarse/loss {:.4f}, coarse/psnr {:.4f}, fine/loss {:.4f}, fine/psnr {:.4f}'
                      .format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                              iter, img_loss, psnr[0], img_loss0, psnr0[0]))

                # go to next iter
            iter += 1
            batch_begin = batch_end

        print('{}//total: {} iters.'.format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), iter))
        # 隔若干轮细化一次四叉树
        concat_start = time.time()
        rgb_gt = torch.cat(rgb_gt_collect, 0)
        rgb_pred = torch.cat(rgb_pred_collect, 0)
        tensor_collect_concat_s = time.time() - concat_start

        dynamic_updated = False
        dynamic_split_added = 0
        dynamic_pruned = 0

        if args.dynamic_tree_update and epoch_id >= args.dynamic_update_after_epoch:
            accum_start = time.time()
            treeManager.accumulate_prune_stats(rgb_gt, rgb_pred)
            error_accumulation_s += time.time() - accum_start
            dynamic_every = max(args.dynamic_update_every, 1)
            dynamic_due = (epoch_id - args.dynamic_update_after_epoch) % dynamic_every == 0
            if dynamic_due:
                time1 = time.time()
                dynamic_split_added, dynamic_pruned = treeManager.dynamic_update_by_loss(
                    args.dynamic_merge_loss_thres,
                    args.dynamic_split_loss_thres,
                    split_max_depth=args.dynamic_split_max_depth,
                    adaptive_coarse_ratio=args.adaptive_coarse_ratio,
                    coarse_ray_ratio_min=args.coarse_ray_ratio_min,
                    coarse_ray_ratio_max=args.coarse_ray_ratio_max,
                    multi_cue_prune=args.multi_cue_prune,
                    prune_loss_weight=args.prune_loss_weight,
                    prune_texture_weight=args.prune_texture_weight,
                    prune_alpha_weight=args.prune_alpha_weight,
                    prune_stability_weight=args.prune_stability_weight,
                    split_only=args.dynamic_split_only,
                    texture_guided_split=args.dynamic_texture_guided_split,
                    texture_only_split=args.dynamic_texture_only_split,
                    protect_texture_recovered=args.dynamic_protect_texture_recovered,
                    split_low_loss_thres=args.dynamic_split_low_loss_thres,
                    texture_thres=args.dynamic_texture_thres,
                    texture_percentile=args.dynamic_texture_percentile,
                    split_metric=args.dynamic_split_metric,
                    split_std_weight=args.dynamic_split_std_weight,
                    texture_prune_protect=args.texture_prune_protect,
                    texture_prune_protect_thres=args.texture_prune_protect_thres,
                    texture_prune_percentile=args.texture_prune_percentile,
                )
                treeManager.reset_prune_stats()
                dynamic_updated = True
                time2 = time.time()
                tree_maintenance_s += time2 - time1
                print('dynamic quadTree update cost {:.2f}s.'.format(time2 - time1))

        if args.prune_after_epoch > 0 and epoch_id <= args.prune_after_epoch:
            accum_start = time.time()
            treeManager.accumulate_prune_stats(rgb_gt, rgb_pred)
            error_accumulation_s += time.time() - accum_start
            if epoch_id == args.prune_after_epoch:
                time1 = time.time()
                treeManager.prune_by_warmup_loss(
                    args.prune_loss_thres,
                    adaptive_coarse_ratio=args.adaptive_coarse_ratio,
                    coarse_ray_ratio_min=args.coarse_ray_ratio_min,
                    coarse_ray_ratio_max=args.coarse_ray_ratio_max,
                    multi_cue_prune=args.multi_cue_prune,
                    prune_loss_weight=args.prune_loss_weight,
                    prune_texture_weight=args.prune_texture_weight,
                    prune_alpha_weight=args.prune_alpha_weight,
                    texture_prune_protect=args.texture_prune_protect,
                    texture_prune_protect_thres=args.texture_prune_protect_thres,
                    texture_prune_percentile=args.texture_prune_percentile,
                )
                treeManager.reset_prune_stats()
                time2 = time.time()
                tree_maintenance_s += time2 - time1
                print('prune quadTree cost {:.2f}s.'.format(time2 - time1))

        if (
            not args.dynamic_tree_update
            and args.prune_after_epoch <= 0
            and args.subdivide_every > 0
            and epoch_id % args.subdivide_every == 0
            and epoch_id < args.n_epoch - 1
        ):
            time1 = time.time()
            # treeManager.adjust_tree(rgb_gt, rgb_pred, thres=0.005, debug=False)
            treeManager.adjust_tree_multiThread(rgb_gt, rgb_pred, thres=args.subdivide_thres, debug=False)
            time2 = time.time()
            tree_maintenance_s += time2 - time1
            print('adjust quadTree cost {:.2f}s.'.format(time2 - time1))

        tree_stats = treeManager.get_tree_stats()
        epoch_seconds = time.time() - epoch_start_time
        train_rgb_mse = epoch_rgb_mse_sum / max(epoch_loss_ray_num, 1)
        train_rgb0_mse = epoch_rgb0_mse_sum / max(epoch_rgb0_ray_num, 1) if epoch_rgb0_ray_num else None
        stats_csv_start = time.time()
        with open(tree_stats_path, 'a', newline='') as file:
            csv.writer(file).writerow([
                epoch_id,
                args.seed,
                args.prune_after_epoch,
                args.prune_loss_thres,
                int(args.multi_cue_prune),
                args.prune_loss_weight,
                args.prune_stability_weight,
                args.prune_texture_weight,
                args.prune_alpha_weight,
                int(args.texture_prune_protect),
                args.texture_prune_protect_thres,
                args.texture_prune_percentile,
                args.coarse_ray_ratio,
                int(args.adaptive_coarse_ratio),
                args.coarse_ray_ratio_min,
                args.coarse_ray_ratio_max,
                args.coarse_min_rays,
                int(args.prune_final_refine),
                int(args.dynamic_tree_update),
                args.dynamic_update_after_epoch,
                max(args.dynamic_update_every, 1),
                args.dynamic_merge_loss_thres,
                int(args.dynamic_split_only),
                args.dynamic_split_loss_thres,
                args.dynamic_split_metric,
                args.dynamic_split_std_weight,
                int(args.dynamic_texture_guided_split),
                int(args.dynamic_texture_only_split),
                int(args.dynamic_protect_texture_recovered),
                args.dynamic_split_low_loss_thres,
                args.dynamic_texture_thres,
                args.dynamic_texture_percentile,
                args.texture_coarse_ray_boost,
                args.texture_coarse_ray_ratio_max,
                int(args.texture_edge_sampling),
                args.texture_edge_after_epoch,
                int(args.texture_edge_coarse_only),
                args.edge_sample_ratio,
                args.edge_texture_thres,
                args.edge_texture_percentile,
                args.dynamic_split_max_depth,
                int(args.quadtree_l0_sampler),
                args.l0_mix_deep,
                args.l0_mix_coarse,
                args.l0_mix_high_loss,
                args.l0_loss_thres,
                args.l0_sharpness,
                args.l0_uniform_floor,
                rays_o.shape[0],
                tree_stats['leaf_num'],
                tree_stats['deep_leaf_num'],
                tree_stats['coarse_leaf_num'],
                int(
                    (args.prune_after_epoch > 0 and epoch_id >= args.prune_after_epoch)
                    or dynamic_updated
                ),
                int(dynamic_updated),
                dynamic_split_added,
                dynamic_pruned,
                '{:.3f}'.format(epoch_seconds),
                '{:.8f}'.format(train_rgb_mse),
                '{:.8f}'.format(train_rgb0_mse) if train_rgb0_mse is not None else '',
                '{:.3f}'.format(ray_generation_s),
                '{:.3f}'.format(data_shuffling_s),
                '{:.3f}'.format(l0_pdf_s),
                '{:.3f}'.format(network_optimization_s),
                '{:.3f}'.format(tensor_collect_concat_s),
                '{:.3f}'.format(error_accumulation_s),
                '{:.3f}'.format(tree_maintenance_s),
                '',
                '',
                int(args.profile_runtime),
            ])
        stats_csv_s = time.time() - stats_csv_start
        print(
            'quadtree stats: leaves={}, deep={}, coarse={}, epoch_rgb_mse={:.8f}, epoch_rgb0_mse={}'.format(
                tree_stats['leaf_num'],
                tree_stats['deep_leaf_num'],
                tree_stats['coarse_leaf_num'],
                train_rgb_mse,
                '{:.8f}'.format(train_rgb0_mse) if train_rgb0_mse is not None else 'n/a',
            )
        )



        # 隔一个epoch保存一次模型
        path = os.path.join(basedir, expname, '{:03d}.tar'.format(epoch_id))
        checkpoint_start = time.time()
        torch.save({
            'global_epoch': epoch_id,
            'global_iter': global_iter,
            'network_fn_state_dict': render_kwargs_train['network_fn'].state_dict(),
            'network_fine_state_dict': render_kwargs_train['network_fine'].state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, path)
        print('Saved checkpoints at', path)

        tree_pkl_filename = os.path.join(args.basedir, args.expname, 'treeDivide_{:04d}.pkl'.format(epoch_id))
        with open(tree_pkl_filename, 'wb') as f:
            pickle.dump(treeManager.quadTrees, f)
        checkpoint_io_s = time.time() - checkpoint_start

        if args.profile_runtime:
            profile_path = os.path.join(basedir, expname, 'runtime_breakdown.csv')
            write_header = not os.path.exists(profile_path)
            with open(profile_path, 'a', newline='') as file:
                writer = csv.writer(file)
                if write_header:
                    writer.writerow([
                        'epoch',
                        'ray_list_generation_s',
                        'data_shuffling_s',
                        'l0_pdf_s',
                        'network_optimization_s',
                        'tensor_collect_concat_s',
                        'error_accumulation_s',
                        'tree_maintenance_s',
                        'stats_csv_s',
                        'checkpoint_io_s',
                        'epoch_seconds_before_checkpoint',
                    ])
                writer.writerow([
                    epoch_id,
                    '{:.3f}'.format(ray_generation_s),
                    '{:.3f}'.format(data_shuffling_s),
                    '{:.3f}'.format(l0_pdf_s),
                    '{:.3f}'.format(network_optimization_s),
                    '{:.3f}'.format(tensor_collect_concat_s),
                    '{:.3f}'.format(error_accumulation_s),
                    '{:.3f}'.format(tree_maintenance_s),
                    '{:.3f}'.format(stats_csv_s),
                    '{:.3f}'.format(checkpoint_io_s),
                    '{:.3f}'.format(epoch_seconds),
                ])

        print('one step finished. cost time: {}s.'.format(int(time.time()-epoch_start_time)))

        



if __name__=='__main__':
    # torch.set_default_tensor_type('torch.FloatTensor')

    start_time = time.time()

    train()

    end_time = time.time()
    print('train complete. time={:.1f}s.'.format(end_time - start_time))
