import torch
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import threading
import torch.nn.functional as F
from tqdm import tqdm
from typing import List
import threadpool

from image_process import ImageProcessor
from run_nerf_helpers import get_rays


class QuadTreeNode:
    """四叉树节点"""
    def __init__(self, x0, y0, x1, y1):
        """
        :param x0, y0, x1, y1: 节点区域左上角、右下角坐标
        """
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        self.children = []
        self.warmup_loss_mean = None
        self.warmup_loss_std = None
        self.adaptive_coarse_ratio = None
        self.prune_score = None
        self.texture_score = None
        self.alpha_score = None
        self.texture_protected = False

    def get_error(self, img):
        """
        计算节点块内的像素均方误差
        :param img: [h, w, 3]
        :return:
        """
        # Implementation note：如果划分的块面积小于一个像素点^2，怎么办？
        x0 = math.ceil(self.x0)
        x1 = math.floor(self.x1)
        y0 = math.ceil(self.y0)
        y1 = math.floor(self.y1)
        if torch.is_tensor(img):
            pixels = img[x0: x1, y0:y1, :].cpu().detach()
        else:
            pixels = img[x0: x1, y0:y1, :]

        red = pixels[:, :, 0]
        r_avg = np.mean(red)
        r_mse = np.square(np.subtract(red, r_avg)).mean()
        blue = pixels[:, :, 1]
        b_avg = np.mean(blue)
        b_mse = np.square(np.subtract(blue, b_avg)).mean()
        green = pixels[:, :, 2]
        g_avg = np.mean(green)
        g_mse = np.square(np.subtract(green, g_avg)).mean()

        return r_mse + b_mse + g_mse

    def subdivide_once(self):
        """
        在当前节点上进行一次划分，新建立四个孩子节点，替代现在的self.children=[]
        """
        midx = (self.x0 + self.x1) / 2
        midy = (self.y0 + self.y1) / 2
        # 左上
        node1 = QuadTreeNode(self.x0, self.y0, midx, midy)
        # 左下
        node2 = QuadTreeNode(midx, self.y0, self.x1, midy)
        # 右上
        node3 = QuadTreeNode(self.x0, midy, midx, self.y1)
        # 右下
        node4 = QuadTreeNode(midx, midy, self.x1, self.y1)

        self.children = [node1, node2, node3, node4]

    @property
    def area(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def __str__(self):
        return "({:.1f}, {:.1f}), ({:.1f}, {:.1f})".format(self.x0, self.y0, self.x1, self.y1)


class QuadTree:
    """四叉树"""
    def __init__(self, image: torch.Tensor, stdThres: float, max_depth: int):
        """
        :param image: [h, w, 3]
        :param stdThres:
        """
        self.H, self.W = image.shape[:2]
        self.threshold = stdThres
        self.image = image
        self.root = QuadTreeNode(0, 0, self.H, self.W)
        self.init_subdivide_v1(max_depth)
        self.minArea = self.H * self.W / (4 ** (max_depth-1))      # 存储当前最小叶子节点的面积，给QuadTreeManager.gen_rays_v3用

    def init_subdivide_v1(self, max_depth):
        """
        第一次划分是均匀的四叉树，横着竖着从中间切两刀
        """
        recursive_subdivide(self.root, self.threshold, self.image, 1, max_depth)

    def init_subdivide_v2(self, max_depth):
        # 第一次不均匀划分，判断划分线两侧error差异越大越好。横竖各分一刀，
        # naive implementation: 在六等分线中选一条
        # 贪心：水平方向和竖直方向独立地选取
        horizontal_split_pos = [int(self.H / 6 * i) for i in range(1, 6)]
        max_error_diff = -1
        best_hori_pos = -1
        for pos in horizontal_split_pos:
            top_node = QuadTreeNode(0, 0, pos, self.W)
            top_error = top_node.get_error(self.image)
            bot_node = QuadTreeNode(pos, 0, self.H, self.W)
            bot_error = bot_node.get_error(self.image)
            error_diff = abs(top_error - bot_error)
            if error_diff > max_error_diff:
                max_error_diff = error_diff
                best_hori_pos = pos

        vertical_split_pos = [int(self.W / 6 * i) for i in range(1, 6)]
        max_error_diff = -1
        best_verti_pos = -1
        for pos in vertical_split_pos:
            left_node = QuadTreeNode(0, 0, self.H, pos)
            left_error = left_node.get_error(self.image)
            right_node = QuadTreeNode(0, pos, self.H, self.W)
            right_error = right_node.get_error(self.image)
            error_diff = abs(left_error - right_error)
            if error_diff > max_error_diff:
                max_error_diff = error_diff
                best_verti_pos = pos

        # 左上
        node1 = QuadTreeNode(0, 0, best_hori_pos, best_verti_pos)
        recursive_subdivide(node1, self.threshold, self.image, 2, max_depth)
        # 左下
        node2 = QuadTreeNode(best_hori_pos, 0, self.H, best_verti_pos)
        recursive_subdivide(node2, self.threshold, self.image, 2, max_depth)
        # 右上
        node3 = QuadTreeNode(0, best_verti_pos, best_hori_pos, self.W)
        recursive_subdivide(node3, self.threshold, self.image, 2, max_depth)
        # 右下
        node4 = QuadTreeNode(best_hori_pos, best_verti_pos, self.H, self.W)
        recursive_subdivide(node4, self.threshold, self.image, 2, max_depth)

        self.root.children = [node1, node2, node3, node4]


    def visualize_tree(self, filename):
        imgc = self.image.numpy().copy() * 255.0
        c = get_children(self.root)
        for n in c:
            # Draw a rectangle
            imgc = cv2.rectangle(imgc, (int(n.y0), int(n.x0)), (int(n.y1), int(n.x1)), (0, 0, 0), 1)

        cv2.imwrite('debug/'+filename+'.jpg', imgc[:, :, [2,1,0]])
        return imgc


class QuadTreeManager:
    """四叉树管理器：包括输入图像和光线、划分四叉树、获得每个叶子节点的采样光线和GT color等"""
    def __init__(self, H, W, K, images, poses, mseThres=0.1, max_depth=5, alpha_images=None):
        """
        :param dataset: one of NeRFDataset, LLFFDataset, NSVFDataset, CO3DDataset
        :param self.images: torch.Tensor([n_images, h, w, 3]
        :param max_depth: 指定树的最大层数。根节点也算一层
        """
        self.n_images, self.h, self.w = poses.shape[0], H, W
        self.images = images
        self.alpha_images = alpha_images
        self.epoch_size = self.n_images * self.h * self.w
        self.processor = ImageProcessor(self.images, scale=0)
        self.texture_norm = self._build_texture_norm()
        self.alpha_norm = self._build_alpha_norm()

        dirs = []
        origins = []

        for i in range(self.n_images):
            rays_o, rays_d = get_rays(H, W, K, poses[i])
            dirs.append(rays_d)
            origins.append(rays_o)


        self.dirs = torch.stack(dirs, 0)
        self.origins = torch.stack(origins, 0)

        # debug
        # self.n_images = 4
        self.quadTrees = []
        print('init QuadTrees...')
        for i in tqdm(range(self.n_images)):
            self.quadTrees.append(QuadTree(self.images[i].numpy(), mseThres, max_depth))
        print('{} QuadTrees created.'.format(self.n_images))
        self.cur_level = max_depth  # 当前四叉树的最深深度，留着给gen_rays_v4用

        self.childrens = [get_children(self.quadTrees[i].root) for i in range(self.n_images)]
        self.prune_stats = None

    def _build_texture_norm(self):
        sharp_stack = np.stack(self.processor.sharp_imgs, 0).astype(np.float32)
        sharp_max = np.max(sharp_stack)
        if sharp_max <= 1e-8:
            return np.zeros_like(sharp_stack, dtype=np.float32)
        return sharp_stack / sharp_max

    def _build_alpha_norm(self):
        if self.alpha_images is None:
            return np.zeros((self.n_images, self.h, self.w), dtype=np.float32)
        if torch.is_tensor(self.alpha_images):
            alpha_np = self.alpha_images.detach().cpu().numpy()
        else:
            alpha_np = self.alpha_images
        alpha_np = np.asarray(alpha_np, dtype=np.float32)
        if alpha_np.ndim == 4:
            alpha_np = alpha_np[..., 0]
        return np.clip(alpha_np, 0.0, 1.0)

    def visualize_subdivide(self, tree_id=-1, filename_prefix='tree_subdivide'):
        """
        可视化四叉树的划分情况
        :param tree_id: 如果指定为-1，则可视化所有树
        :return:
        """
        if tree_id == -1:
            for i in range(self.n_images):
                self.quadTrees[i].visualize_tree('tree_subdivide_'+str(i))
        else:
            self.quadTrees[tree_id].visualize_tree('tree_subdivide_'+str(tree_id))

    def visualize_split_and_sample_points(self, img_id, selected_pixel):
        """
        同时可视化四叉树划分和在树上的采样点
        """
        imgc = self.images[img_id].numpy().copy() * 255.0
        c = get_children(self.quadTrees[img_id].root)
        for n in c:
            # Draw a rectangle
            imgc = cv2.rectangle(imgc, (int(n.y0), int(n.x0)), (int(n.y1), int(n.x1)), (0, 0, 0), 1)

        for x, y in selected_pixel.numpy():
            imgc = cv2.circle(imgc, (int(y), int(x)), 0, (255, 0, 0), -1)

        cv2.imwrite('debug/tree_sample_points_{}.jpg'.format(img_id), imgc[:, :, [2, 1, 0]])

    def visualize_split(self, img_id):
        imgc = self.images[img_id].numpy().copy() * 255.0
        c = get_children(self.quadTrees[img_id].root)
        for n in c:
            # Draw a rectangle
            imgc = cv2.rectangle(imgc, (int(n.y0), int(n.x0)), (int(n.y1), int(n.x1)), (0, 0, 0), 1)

        cv2.imwrite('debug/tree_split_{}.jpg'.format(img_id), imgc[:, :, [2, 1, 0]])

    def gen_rays_v3(self, down_scale=16, debug=False, last_epoch=False):
        """
        在v2中，我们在每个叶子节点里都取固定数量的光线，保证图片上的总光线数等于plenoxel中的光线数。
        在这一版中，我们考虑在非最底层叶子节点处采样更少的光线：如果某个节点在某一次adjust时没有被分（节点面积<当前最小节点面积），
        那么以后每次都只在这个节点里采10条光线。因为没有被细分代表这个块已经学好了，没必要在上面再投入更多的光线。
        :param down_scale: 下采样光线的倍数
        :param debug: 如果设置为true，在处理时保存所有采样像素点坐标，用于可视化
        """

        scale = 1000
        ray_num_per_image = self.epoch_size / self.n_images / down_scale
        ray_num_per_pixel = ray_num_per_image / self.h / self.w
        # 构造光线用
        result_rgb = []
        result_dir = []
        result_origin = []
        # 后面调整四叉树时用
        self.result_leaf_id = []                         # [N, 2], N采样像素个数，2分别表示图片id、叶子节点编号
        # debug时，visualize用
        result_selected_pixel = []

        if last_epoch:
            new_quadTrees = [QuadTree(self.images[i], 0, 1) for i in range(self.n_images)]
            new_childrens = [get_children(new_quadTrees[i].root) for i in range(self.n_images)]
            self.quadTrees = new_quadTrees
            self.childrens = new_childrens

        for img_i in tqdm(range(self.n_images)):
            img_normalized_pixel = []
            for leaf_id, child in enumerate(self.childrens[img_i]):
                if child.area > self.quadTrees[img_i].minArea + 0.01:
                    ray_num = 10
                else:
                    ray_num = int(child.area * ray_num_per_pixel)       # 最底层叶子节点的光线数由面积*平均每个像素采样点数来决定
                selected_pixel_x = torch.randint(int(child.x0 * scale), int((child.x1 - 0.01) * scale),
                                                 (ray_num,)) / scale
                selected_pixel_y = torch.randint(int(child.y0 * scale), int((child.y1 - 0.01) * scale),
                                                 (ray_num,)) / scale
                seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)

                if debug:
                    result_selected_pixel.append(seleted_pixel)

                # 归一化到[-1, 1]
                normalized_pixel = seleted_pixel / torch.Tensor([self.h / 2, self.w / 2]) - 1
                img_normalized_pixel.append(normalized_pixel)
                self.result_leaf_id.append(torch.Tensor([[img_i, leaf_id]]).repeat([ray_num, 1]))

            img_normalized_pixel = torch.cat(img_normalized_pixel, 0).unsqueeze(0).unsqueeze(2)  # [1, leaf_ray_num, 1, 2]

            # [2 or 3, leaf_num]
            interpolated_rgb = F.grid_sample(self.images[img_i:img_i + 1].permute(0, 3, 1, 2),
                                             img_normalized_pixel).squeeze()
            interpolated_dir = F.grid_sample(self.dirs[img_i:img_i + 1].permute(0, 3, 1, 2),
                                             img_normalized_pixel).squeeze()
            interpolated_origin = F.grid_sample(self.origins[img_i:img_i + 1].permute(0, 3, 1, 2),
                                                img_normalized_pixel).squeeze()

            result_rgb.append(interpolated_rgb)
            result_dir.append(interpolated_dir)
            result_origin.append(interpolated_origin)

            if debug:
                result_selected_pixel = torch.cat(result_selected_pixel, 0)     # [N, 2]
                self.visualize_split_and_sample_points(img_i, result_selected_pixel)
                result_selected_pixel = []

        result_rgb = torch.cat(result_rgb, 1).transpose(0, 1)
        ray_num = result_rgb.shape[0]
        shuffle_index = torch.randperm(ray_num)
        result_rgb = result_rgb[shuffle_index].contiguous()
        result_dir = torch.cat(result_dir, 1).transpose(0, 1)[shuffle_index].contiguous()
        result_origin = torch.cat(result_origin, 1).transpose(0, 1)[shuffle_index].contiguous()
        # [N, 2], N采样像素个数，2分别表示图片id、叶子节点编号
        self.result_leaf_id = torch.cat(self.result_leaf_id, 0)[shuffle_index]

        return result_origin, result_dir, result_rgb

    def gen_rays_v3_1(self, down_scale=16, debug=False, last_epoch=False):
        """
        v3的只采整数像素点的单线程版本。
        :param down_scale: 下采样光线的倍数
        :param debug: 如果设置为true，在处理时保存所有采样像素点坐标，用于可视化
        """

        ray_num_per_image = self.epoch_size / self.n_images / down_scale
        ray_num_per_pixel = ray_num_per_image / self.h / self.w
        # 构造光线用
        result_rgb = []
        result_dir = []
        result_origin = []
        # 后面调整四叉树时用
        self.result_leaf_id = []                         # [N, 2], N采样像素个数，2分别表示图片id、叶子节点编号
        # debug时，visualize用
        result_selected_pixel = []

        if last_epoch:
            new_quadTrees = [QuadTree(self.images[i], 0, 1) for i in range(self.n_images)]
            new_childrens = [get_children(new_quadTrees[i].root) for i in range(self.n_images)]
            self.quadTrees = new_quadTrees
            self.childrens = new_childrens

        for img_i in tqdm(range(self.n_images)):
            # 本张图片上采出的所有整数位置像素点
            all_selected_pixel = []
            for leaf_id, child in enumerate(self.childrens[img_i]):
                if child.area > self.quadTrees[img_i].minArea + 0.01:
                    ray_num = 10
                else:
                    ray_num = int(child.area * ray_num_per_pixel)       # 最底层叶子节点的光线数由面积*平均每个像素采样点数来决定
                selected_pixel_x = torch.randint(math.ceil(child.x0), math.ceil(child.x1), (ray_num,)).cpu()
                selected_pixel_y = torch.randint(math.ceil(child.y0), math.ceil(child.y1), (ray_num,)).cpu()
                seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)

                all_selected_pixel.append(seleted_pixel)

                if debug:
                    result_selected_pixel.append(seleted_pixel)

                self.result_leaf_id.append(torch.Tensor([[img_i, leaf_id]]).repeat([ray_num, 1]).cpu())

            all_selected_pixel = torch.cat(all_selected_pixel, 0)
            interpolated_rgb = self.images[img_i][all_selected_pixel[:, 0], all_selected_pixel[:, 1], :].transpose(0, 1)
            interpolated_dir = self.dirs[img_i][all_selected_pixel[:, 0], all_selected_pixel[:, 1], :].transpose(0, 1)
            interpolated_origin = self.origins[img_i][all_selected_pixel[:, 0], all_selected_pixel[:, 1], :].transpose(0, 1)

            result_rgb.append(interpolated_rgb)
            result_dir.append(interpolated_dir)
            result_origin.append(interpolated_origin)

            if debug:
                result_selected_pixel = torch.cat(result_selected_pixel, 0)     # [N, 2]
                self.visualize_split_and_sample_points(img_i, result_selected_pixel)
                result_selected_pixel = []

        result_rgb = torch.cat(result_rgb, 1).transpose(0, 1)
        ray_num = result_rgb.shape[0]
        shuffle_index = torch.randperm(ray_num).cpu()
        result_rgb = result_rgb[shuffle_index].contiguous()
        result_dir = torch.cat(result_dir, 1).transpose(0, 1)[shuffle_index].contiguous()
        result_origin = torch.cat(result_origin, 1).transpose(0, 1)[shuffle_index].contiguous()
        # [N, 2], N采样像素个数，2分别表示图片id、叶子节点编号
        self.result_leaf_id = torch.cat(self.result_leaf_id, 0)[shuffle_index]

        return result_origin, result_dir, result_rgb

    def gen_rays_v3_multiThread(self, down_scale=16, prob=True, randSamp_proc=0.95, debug=False,
                                last_epoch=False, coarse_ray_ratio=0.0, coarse_min_rays=10,
                                adaptive_coarse_ratio=False, coarse_ray_ratio_min=0.05,
                                coarse_ray_ratio_max=0.20,
                                texture_coarse_ray_boost=0.0,
                                texture_coarse_ray_ratio_max=0.40,
                                texture_edge_sampling=False,
                                texture_edge_coarse_only=False,
                                edge_sample_ratio=0.30,
                                edge_texture_thres=0.05,
                                edge_texture_percentile=90.0):
        """
        gen_rays_v3的多线程版本
        """
        ray_num_per_image = self.epoch_size / self.n_images / down_scale
        ray_num_per_pixel = ray_num_per_image / self.h / self.w
        result_rgb = [[] for i in range(self.n_images)]
        result_dir = [[] for i in range(self.n_images)]
        result_origin = [[] for i in range(self.n_images)]
        result_leaf_id = [[] for i in range(self.n_images)]

        thread_vars = []
        # 如果是最后一轮，构造一堆新的、没有分割过的四叉树，因为最后一轮要在全像素点上采样
        if last_epoch:

            new_quadTrees = [QuadTree(self.images[i], 0, 1) for i in range(self.n_images)]
            new_childrens = [get_children(new_quadTrees[i].root) for i in range(self.n_images)]
            for tree_id in range(self.n_images):
                thread_vars.append((None, {
                    'manager': self, 'root': new_quadTrees[tree_id], 'tree_id': tree_id,
                    'children': new_childrens[tree_id], 'ray_num_per_pixel': ray_num_per_pixel,
                    'result_rgb': result_rgb, 'result_dir': result_dir, 'result_origin': result_origin,
                    'result_leaf_id': result_leaf_id, 'prob': prob, 'randSamp_proc': randSamp_proc, 'debug': debug,
                    'coarse_ray_ratio': coarse_ray_ratio, 'coarse_min_rays': coarse_min_rays,
                    'adaptive_coarse_ratio': adaptive_coarse_ratio,
                    'coarse_ray_ratio_min': coarse_ray_ratio_min,
                    'coarse_ray_ratio_max': coarse_ray_ratio_max,
                    'texture_coarse_ray_boost': texture_coarse_ray_boost,
                    'texture_coarse_ray_ratio_max': texture_coarse_ray_ratio_max,
                    'texture_edge_sampling': texture_edge_sampling,
                    'texture_edge_coarse_only': texture_edge_coarse_only,
                    'edge_sample_ratio': edge_sample_ratio,
                    'edge_texture_thres': edge_texture_thres,
                    'edge_texture_percentile': edge_texture_percentile,
                }))
        else:
            for tree_id in range(self.n_images):
                thread_vars.append((None, {
                    'manager': self, 'root': self.quadTrees[tree_id], 'tree_id': tree_id,
                    'children': self.childrens[tree_id], 'ray_num_per_pixel': ray_num_per_pixel,
                    'result_rgb': result_rgb, 'result_dir': result_dir, 'result_origin': result_origin,
                    'result_leaf_id': result_leaf_id, 'prob': prob, 'randSamp_proc': randSamp_proc, 'debug': debug,
                    'coarse_ray_ratio': coarse_ray_ratio, 'coarse_min_rays': coarse_min_rays,
                    'adaptive_coarse_ratio': adaptive_coarse_ratio,
                    'coarse_ray_ratio_min': coarse_ray_ratio_min,
                    'coarse_ray_ratio_max': coarse_ray_ratio_max,
                    'texture_coarse_ray_boost': texture_coarse_ray_boost,
                    'texture_coarse_ray_ratio_max': texture_coarse_ray_ratio_max,
                    'texture_edge_sampling': texture_edge_sampling,
                    'texture_edge_coarse_only': texture_edge_coarse_only,
                    'edge_sample_ratio': edge_sample_ratio,
                    'edge_texture_thres': edge_texture_thres,
                    'edge_texture_percentile': edge_texture_percentile,
                }))

        pool = threadpool.ThreadPool(1)     # 7 !
        # Implementation note: v3非整数点采样，v3_1整数点采样
        requests = threadpool.makeRequests(gen_rays_v3_1_subThread, thread_vars)
        [pool.putRequest(req) for req in requests]
        pool.wait()

        result_rgb = torch.cat(result_rgb, 0)
        result_dir = torch.cat(result_dir, 0)
        result_origin = torch.cat(result_origin, 0)
        result_leaf_id = torch.cat(result_leaf_id, 0)

        shuffle_index = torch.randperm(result_rgb.shape[0])

        result_rgb = result_rgb[shuffle_index]
        result_dir = result_dir[shuffle_index]
        result_origin = result_origin[shuffle_index]
        self.result_leaf_id = result_leaf_id[shuffle_index]

        return result_origin, result_dir, result_rgb

    def gen_rays_v4(self, sampler_ret, down_scale=1, debug=False):
        """
        在v4版本里，我们把光线采样做成离线的，在每次调用gen_rays只是去索引每个叶子节点里面采好的颜色和光线。
        """

        # 构造光线用
        result_rgb = []
        result_dir = []
        result_origin = []
        # 后面调整四叉树时用
        self.result_leaf_id = []  # [N, 2], N采样像素个数，2分别表示图片id、叶子节点编号
        # debug时，visualize用
        result_selected_pixel = []

        n_block_side = 2 ** (self.cur_level - 1)  # 每个边上有多少段
        block_h_length = self.h / n_block_side
        block_w_length = self.w / n_block_side
        for img_i in tqdm(range(self.n_images)):
            for leaf_id, child in enumerate(self.childrens[img_i]):
                if child.area > self.quadTrees[img_i].minArea + 0.01:
                    ray_num = 10
                    selected_pixel_x = torch.randint(math.ceil(child.x0), math.ceil(child.x1), (ray_num,))
                    selected_pixel_y = torch.randint(math.ceil(child.y0), math.ceil(child.y1 - 0.01), (ray_num,))
                    seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)
                    interpolated_rgb = self.images[img_i][seleted_pixel[:, 0], seleted_pixel[:, 1], :]
                    interpolated_dir = self.dirs[img_i][seleted_pixel[:, 0], seleted_pixel[:, 1], :]
                    interpolated_origin = self.origins[img_i][seleted_pixel[:, 0], seleted_pixel[:, 1], :]
                else:
                    all_level_pixel = sampler_ret[img_i][self.cur_level]
                    # all_level_rgb = sampler_ret[img_i][self.cur_level][0]
                    # all_level_dir = sampler_ret[img_i][self.cur_level][1]
                    # all_level_origin = sampler_ret[img_i][self.cur_level][2]
                    ray_num = all_level_pixel.shape[2]

                    coorh = int(child.x0 // block_h_length)
                    coorw = int(child.y0 // block_w_length)
                    block_pixels = all_level_pixel[coorh][coorw]
                    interpolated_rgb = self.images[img_i][block_pixels[:, 0], block_pixels[:, 1], :]
                    interpolated_dir = self.dirs[img_i][block_pixels[:, 0], block_pixels[:, 1], :]
                    interpolated_origin = self.origins[img_i][block_pixels[:, 0], block_pixels[:, 1], :]

                # [tree_ray_num, 2 or 3]
                result_rgb.append(interpolated_rgb)
                result_dir.append(interpolated_dir)
                result_origin.append(interpolated_origin)
                self.result_leaf_id.append(torch.Tensor([[img_i, leaf_id]]).repeat([ray_num, 1]))

            if debug:
                result_selected_pixel = sampler_ret[img_i]
                self.visualize_split_and_sample_points(img_i, result_selected_pixel)

        result_rgb = torch.cat(result_rgb, 0)
        ray_num = result_rgb.shape[0]
        shuffle_index = torch.randperm(ray_num)
        result_rgb = result_rgb[shuffle_index]
        result_dir = torch.cat(result_dir, 0)[shuffle_index]
        result_origin = torch.cat(result_origin, 0)[shuffle_index]
        # [N, 2], N采样像素个数，2分别表示图片id、叶子节点编号
        self.result_leaf_id = torch.cat(self.result_leaf_id, 0)[shuffle_index]

        return result_origin, result_dir, result_rgb


    def adjust_tree(self, rgb_gt, rgb_pred, thres=0.01, debug=False):
        """
        根据每一块叶子节点内的loss，决定是否要对这一块进行细分。如果某一块loss的均值大于给定阈值，就细分，改变self.childrens里这个节点的children属性
        loss跟树和节点编号的对应关系存在self.result_leaf_id中
        # self.result_ray_offset: torch.LongTensor([n_images+1]), 标记每个树上光线数目的偏移量，用于后面分离每个树上的光线
        :param rgb_gt, rgb_pred: [N, 1]
        :return:
        """
        loss = torch.abs(rgb_gt - rgb_pred).detach()

        updated_leaf_num = 0
        for img_i in tqdm(range(self.n_images)):
            img_i_idx = torch.where(self.result_leaf_id[:, 0] == img_i)
            img_i_leaves = self.result_leaf_id[img_i_idx][:, 1]
            img_i_loss = loss[img_i_idx]

            minArea = self.quadTrees[img_i].minArea  # 细分前第i棵树的最小叶子节点面积
            for leaf_i in range(len(self.childrens[img_i])):
                leaf_i_idx = torch.where(img_i_leaves == leaf_i)
                leaf_i_loss = img_i_loss[leaf_i_idx]
                # 如果块内的平均loss大于阈值，进行一次划分
                # Implementation note 最小loss结果会如何？
                if leaf_i_loss.mean() > thres:
                    assert self.childrens[img_i][leaf_i].children == []
                    # 只有当这个叶子节点是最底层叶子节点时才细分。不然细分的话也没什么用
                    if self.childrens[img_i][leaf_i].area == minArea:
                        self.childrens[img_i][leaf_i].subdivide_once()
                        updated_leaf_num += 1

                        # 更新当前最小叶子节点面积
                        if self.quadTrees[img_i].minArea == minArea:
                            self.quadTrees[img_i].minArea /= 4

        print('{} leaves subdivided.'.format(updated_leaf_num))
        # 更新self.childrens
        self.childrens = [get_children(self.quadTrees[i].root) for i in range(self.n_images)]

        if debug:
            self.visualize_subdivide(tree_id=-1)

    def adjust_tree_multiThread(self, rgb_gt, rgb_pred, thres=0.001, debug=False):
        """
        self.adjust_tree函数的多线程方法
        :return:
        """
        loss = torch.abs(rgb_gt - rgb_pred).detach()

        thread_vars = []
        for tree_id in range(self.n_images):
            thread_vars.append((None, {
                'manager': self, 'img_i': tree_id, 'result_leaf_id': self.result_leaf_id, 'loss': loss,
                'children': self.childrens[tree_id], 'thres': thres, 'tree_i': self.quadTrees[tree_id]
            }))

        pool = threadpool.ThreadPool(10)
        requests = threadpool.makeRequests(adjust_tree_subThread, thread_vars)
        [pool.putRequest(req) for req in requests]
        pool.wait()

        total_child_num = sum([len(children) for children in self.childrens])
        print('After sudivide, there are {} child nodes'.format(total_child_num))
        self.cur_level += 1

        if debug:
            self.visualize_subdivide(tree_id=-1)

    def accumulate_prune_stats(self, rgb_gt, rgb_pred):
        """Accumulate warmup rendering loss for the current leaf partition."""
        if self.prune_stats is None:
            self.prune_stats = [{} for _ in range(self.n_images)]

        ray_loss = torch.abs(rgb_gt - rgb_pred).detach()
        if ray_loss.ndim > 1:
            ray_loss = ray_loss.mean(dim=-1)

        for img_i in range(self.n_images):
            img_i_idx = torch.where(self.result_leaf_id[:, 0] == img_i)[0]
            img_i_leaves = self.result_leaf_id[img_i_idx][:, 1].long()
            img_i_loss = ray_loss[img_i_idx]

            for leaf_i in img_i_leaves.unique().tolist():
                leaf_loss = img_i_loss[img_i_leaves == leaf_i]
                leaf = self.childrens[img_i][leaf_i]
                loss_sum, loss_sumsq, sample_count = unpack_loss_stat(
                    self.prune_stats[img_i].get(id(leaf), (0.0, 0))
                )
                prev_loss_max = loss_stat_max(self.prune_stats[img_i].get(id(leaf), (0.0, 0)))
                self.prune_stats[img_i][id(leaf)] = (
                    loss_sum + leaf_loss.sum().item(),
                    loss_sumsq + (leaf_loss * leaf_loss).sum().item(),
                    sample_count + leaf_loss.numel(),
                    max(prev_loss_max, leaf_loss.max().item()),
                )

    def reset_prune_stats(self):
        self.prune_stats = None

    def prune_by_warmup_loss(self, thres, adaptive_coarse_ratio=False,
                             coarse_ray_ratio_min=0.05, coarse_ray_ratio_max=0.20,
                             multi_cue_prune=False, prune_loss_weight=1.0,
                             prune_texture_weight=0.5, prune_alpha_weight=0.5,
                             prune_stability_weight=0.0,
                             texture_prune_protect=False,
                             texture_prune_protect_thres=0.05,
                             texture_prune_percentile=90.0):
        """Collapse warmup-easy subtrees into coarse leaves."""
        if self.prune_stats is None:
            raise RuntimeError('No warmup losses were accumulated before quadtree pruning.')

        self.print_prune_loss_summary()
        if multi_cue_prune:
            print(
                'Multi-cue prune enabled: loss_w={:.3f}, texture_w={:.3f}, alpha_w={:.3f}'.format(
                    prune_loss_weight,
                    prune_texture_weight,
                    prune_alpha_weight,
                )
            )
        if adaptive_coarse_ratio:
            print(
                'Adaptive coarse ratio enabled: min={:.3f}, max={:.3f}, tau={:.6f}'.format(
                    coarse_ray_ratio_min,
                    coarse_ray_ratio_max,
                    thres,
                )
            )
        if prune_stability_weight > 0:
            print('Stability-aware prune enabled: score=mean_loss+{:.3f}*std_loss'.format(
                prune_stability_weight,
            ))
        if texture_prune_protect:
            print('Texture prune protection enabled: p{:.1f} >= {:.6f}'.format(
                texture_prune_percentile,
                texture_prune_protect_thres,
            ))
        pruned_leaf_num = 0
        for img_i in range(self.n_images):
            _, _, _, img_pruned_leaf_num = prune_low_loss_subtrees(
                self.quadTrees[img_i].root,
                self.prune_stats[img_i],
                thres,
                adaptive_coarse_ratio,
                coarse_ray_ratio_min,
                coarse_ray_ratio_max,
                multi_cue_prune,
                self.texture_norm[img_i],
                self.alpha_norm[img_i],
                prune_loss_weight,
                prune_texture_weight,
                prune_alpha_weight,
                prune_stability_weight,
                texture_prune_protect,
                texture_prune_protect_thres,
                texture_prune_percentile,
            )
            pruned_leaf_num += img_pruned_leaf_num

        self.childrens = [get_children(self.quadTrees[i].root) for i in range(self.n_images)]
        total_leaf_num = sum(len(children) for children in self.childrens)
        print('Pruned {} descendant leaves; {} leaves remain.'.format(pruned_leaf_num, total_leaf_num))

    def dynamic_update_by_loss(self, merge_thres, split_thres, split_max_depth=1,
                               adaptive_coarse_ratio=False,
                               coarse_ray_ratio_min=0.05, coarse_ray_ratio_max=0.20,
                               multi_cue_prune=False, prune_loss_weight=1.0,
                               prune_texture_weight=0.5, prune_alpha_weight=0.5,
                               prune_stability_weight=0.0,
                               split_only=False,
                               texture_guided_split=False,
                               texture_only_split=False,
                               protect_texture_recovered=False,
                               split_low_loss_thres=0.010,
                               texture_thres=0.30,
                               texture_percentile=90.0,
                               split_metric='mean',
                               split_std_weight=1.0,
                               texture_prune_protect=False,
                               texture_prune_protect_thres=0.05,
                               texture_prune_percentile=90.0):
        """Update the tree from current-epoch loss stats."""
        if self.prune_stats is None:
            raise RuntimeError('No epoch losses were accumulated before dynamic quadtree update.')

        self.print_prune_loss_summary()

        split_added_leaf_num = 0
        for img_i in range(self.n_images):
            split_added_leaf_num += split_high_loss_coarse_leaves(
                self.quadTrees[img_i].root,
                self.prune_stats[img_i],
                split_thres,
                self.quadTrees[img_i].minArea,
                max(split_max_depth, 0),
                self.texture_norm[img_i],
                texture_guided_split,
                texture_only_split,
                protect_texture_recovered,
                split_low_loss_thres,
                texture_thres,
                texture_percentile,
                split_metric,
                split_std_weight,
            )

        pruned_leaf_num = 0
        if not split_only:
            for img_i in range(self.n_images):
                _, _, _, img_pruned_leaf_num = prune_low_loss_subtrees(
                    self.quadTrees[img_i].root,
                    self.prune_stats[img_i],
                    merge_thres,
                    adaptive_coarse_ratio,
                    coarse_ray_ratio_min,
                    coarse_ray_ratio_max,
                    multi_cue_prune,
                    self.texture_norm[img_i],
                    self.alpha_norm[img_i],
                    prune_loss_weight,
                    prune_texture_weight,
                    prune_alpha_weight,
                    0.0,
                    protect_texture_recovered or texture_prune_protect,
                    texture_prune_protect_thres if texture_prune_protect else texture_thres,
                    texture_prune_percentile if texture_prune_protect else texture_percentile,
                )
                pruned_leaf_num += img_pruned_leaf_num

        self.childrens = [get_children(self.quadTrees[i].root) for i in range(self.n_images)]
        total_leaf_num = sum(len(children) for children in self.childrens)
        print(
            'Dynamic tree update: split_added={}, pruned_descendants={}, leaves remain={}, split_only={}'.format(
                split_added_leaf_num,
                pruned_leaf_num,
                total_leaf_num,
                int(split_only),
            )
        )
        return split_added_leaf_num, pruned_leaf_num

    def print_prune_loss_summary(self):
        losses = []
        stds = []
        for img_stats in self.prune_stats:
            for stat in img_stats.values():
                loss_sum, loss_sumsq, sample_count = unpack_loss_stat(stat)
                mean_loss, std_loss = loss_mean_std(loss_sum, loss_sumsq, sample_count)
                if mean_loss is not None:
                    losses.append(mean_loss)
                    stds.append(std_loss)

        if not losses:
            print('Warmup prune loss summary unavailable: no leaf losses recorded.')
            return

        percentiles = np.percentile(np.asarray(losses), [0, 10, 25, 50, 75, 90, 100])
        labels = ['min', 'p10', 'p25', 'p50', 'p75', 'p90', 'max']
        summary = ', '.join('{}={:.6f}'.format(label, value) for label, value in zip(labels, percentiles))
        print('Warmup leaf L1 loss summary ({} leaves): {}'.format(len(losses), summary))
        if stds:
            std_percentiles = np.percentile(np.asarray(stds), [50, 75, 90])
            print('Warmup leaf L1 std summary: p50={:.6f}, p75={:.6f}, p90={:.6f}'.format(
                std_percentiles[0],
                std_percentiles[1],
                std_percentiles[2],
            ))

    def get_tree_stats(self):
        leaf_num = 0
        deep_leaf_num = 0
        coarse_leaf_num = 0
        for tree, children in zip(self.quadTrees, self.childrens):
            leaf_num += len(children)
            for child in children:
                if child.area <= tree.minArea + 0.01:
                    deep_leaf_num += 1
                else:
                    coarse_leaf_num += 1

        return {
            'leaf_num': leaf_num,
            'deep_leaf_num': deep_leaf_num,
            'coarse_leaf_num': coarse_leaf_num,
        }

    def get_l0_mix_for_sampled_rays(self, deep_mix=0.15, coarse_mix=0.50,
                                    high_loss_mix=0.75, loss_thres=0.001):
        """Return per-ray L0-style PDF mix ratios aligned with result_leaf_id."""
        if not hasattr(self, 'result_leaf_id') or self.result_leaf_id is None:
            raise RuntimeError('No sampled ray-to-leaf mapping is available for quadtree L0 sampling.')

        ray_leaf_ids = self.result_leaf_id.long()
        l0_mix = torch.zeros(ray_leaf_ids.shape[0], dtype=torch.float32)
        deep_mix = float(np.clip(deep_mix, 0.0, 1.0))
        coarse_mix = float(np.clip(coarse_mix, 0.0, 1.0))
        high_loss_mix = float(np.clip(high_loss_mix, 0.0, 1.0))
        loss_thres = float(loss_thres)

        for img_i, children in enumerate(self.childrens):
            ray_idx = torch.where(ray_leaf_ids[:, 0] == img_i)[0]
            if ray_idx.numel() == 0:
                continue

            leaf_mix_values = np.zeros(len(children), dtype=np.float32)
            min_area = self.quadTrees[img_i].minArea
            for leaf_id, child in enumerate(children):
                is_deep_leaf = child.area <= min_area + 0.01
                mix_value = deep_mix if is_deep_leaf else coarse_mix
                mean_loss = getattr(child, 'warmup_loss_mean', None)
                if loss_thres > 0.0 and mean_loss is not None and mean_loss >= loss_thres:
                    mix_value = max(mix_value, high_loss_mix)
                if getattr(child, 'texture_protected', False):
                    mix_value = max(mix_value, high_loss_mix)
                leaf_mix_values[leaf_id] = mix_value

            leaf_mix = torch.from_numpy(leaf_mix_values)
            l0_mix[ray_idx] = leaf_mix[ray_leaf_ids[ray_idx, 1]]

        return l0_mix


    def visualize_loss_distribute(self, loss):
        """
        在图片上给每个像素点的loss染色，loss越低，越从红色变为绿色。这是为了展示随着训练的进行，空白区域确实不需要投入太多关注
        :param loss:
        :return:
        """
        pass


def gen_rays_v3_1_subThread(manager: QuadTreeManager, root: QuadTree, tree_id: int, children, ray_num_per_pixel: int,
                          result_rgb: List, result_dir: List, result_origin: List,
                          result_leaf_id: List, prob: bool, randSamp_proc: float, debug: bool,
                          coarse_ray_ratio: float = 0.0, coarse_min_rays: int = 10,
                          adaptive_coarse_ratio: bool = False, coarse_ray_ratio_min: float = 0.05,
                          coarse_ray_ratio_max: float = 0.20,
                          texture_coarse_ray_boost: float = 0.0,
                          texture_coarse_ray_ratio_max: float = 0.40,
                          texture_edge_sampling: bool = False,
                          texture_edge_coarse_only: bool = False,
                          edge_sample_ratio: float = 0.30,
                          edge_texture_thres: float = 0.05,
                          edge_texture_percentile: float = 90.0):
    """
    这是QuadTreeManager.gen_rays_v3_subThread的3.1版本，在这里我们只用整数像素点采样光线，目的是证明非整数像素点采光线是有效的
    """

    all_selected_pixel = []
    for leaf_id, child in enumerate(children):
        is_coarse_leaf = child.area > root.minArea + 0.01
        if is_coarse_leaf:
            child_ratio = coarse_ray_ratio
            if adaptive_coarse_ratio:
                adaptive_ratio = getattr(child, 'adaptive_coarse_ratio', None)
                child_ratio = (
                    adaptive_ratio
                    if adaptive_ratio is not None
                    else coarse_ray_ratio_min
                )
                child_ratio = min(max(child_ratio, coarse_ray_ratio_min), coarse_ray_ratio_max)
            if texture_coarse_ray_boost > 0:
                texture_score = getattr(child, 'texture_score', 0.0) or 0.0
                child_ratio = child_ratio * (1.0 + texture_coarse_ray_boost * texture_score)
                child_ratio = min(max(child_ratio, coarse_ray_ratio_min), texture_coarse_ray_ratio_max)
            ray_num = max(1, coarse_min_rays, int(child.area * ray_num_per_pixel * child_ratio))
        else:
            ray_num = int(child.area * ray_num_per_pixel)  # 最底层叶子节点的光线数由面积*平均每个像素采样点数来决定

        edge_score = 0.0
        if texture_edge_sampling and (not texture_edge_coarse_only or is_coarse_leaf):
            edge_score = node_region_percentile(
                manager.texture_norm[tree_id],
                child,
                edge_texture_percentile,
            )
            child.texture_score = max(getattr(child, 'texture_score', 0.0) or 0.0, edge_score)

        use_edge_sampling = (
            texture_edge_sampling
            and ray_num > 1
            and edge_sample_ratio > 0
            and (not texture_edge_coarse_only or is_coarse_leaf)
            and edge_score >= edge_texture_thres
        )

        if use_edge_sampling:
            edge_ratio = min(max(edge_sample_ratio, 0.0), 1.0)
            edge_ray_num = min(max(int(ray_num * edge_ratio), 1), ray_num)
            rand_ray_num = ray_num - edge_ray_num
            sharp_images = manager.processor.sharp_imgs[tree_id]
            image_block = sharp_images[int(child.x0): int(child.x1), int(child.y0): int(child.y1)]
            seleted_pixel = manager.processor.sample_pixels(image_block, edge_ray_num)
            all_selected_pixel.append(seleted_pixel + torch.LongTensor([int(child.x0), int(child.y0)]))

            if rand_ray_num > 0:
                selected_pixel_x = torch.randint(math.ceil(child.x0), math.ceil(child.x1), (rand_ray_num,))
                selected_pixel_y = torch.randint(math.ceil(child.y0), math.ceil(child.y1 - 0.01), (rand_ray_num,))
                seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)
                all_selected_pixel.append(seleted_pixel)

        elif prob:
            # Implementation note: 一大半光线用概率方法采，一小半光线随机采
            ray_num1 = int(ray_num * (1-randSamp_proc))
            ray_num2 = ray_num - ray_num1
            sharp_images = manager.processor.sharp_imgs[tree_id]
            image_block = sharp_images[int(child.x0): int(child.x1), int(child.y0): int(child.y1)]
            seleted_pixel = manager.processor.sample_pixels(image_block, ray_num1)
            all_selected_pixel.append(seleted_pixel + torch.LongTensor([int(child.x0), int(child.y0)]))

            selected_pixel_x = torch.randint(math.ceil(child.x0), math.ceil(child.x1), (ray_num2,))
            selected_pixel_y = torch.randint(math.ceil(child.y0), math.ceil(child.y1 - 0.01), (ray_num2,))
            seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)
            all_selected_pixel.append(seleted_pixel)

        else:
            selected_pixel_x = torch.randint(math.ceil(child.x0), math.ceil(child.x1), (ray_num,))
            selected_pixel_y = torch.randint(math.ceil(child.y0), math.ceil(child.y1 - 0.01), (ray_num,))
            seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)
            all_selected_pixel.append(seleted_pixel)
        # selected_pixel_x = torch.randint(math.ceil(child.x0), math.ceil(child.x1), (ray_num,))
        # selected_pixel_y = torch.randint(math.ceil(child.y0), math.ceil(child.y1), (ray_num,))
        # seleted_pixel = torch.stack([selected_pixel_x, selected_pixel_y], 1)

        result_leaf_id[tree_id].append(torch.Tensor([[tree_id, leaf_id]]).repeat([ray_num, 1]))

    # [tree_ray_num, 2]
    all_normalized_pixel = torch.cat(all_selected_pixel, 0)

    # debug，看一下采样点的分布情况
    if False:
        # manager.visualize_split_and_sample_points(tree_id, all_normalized_pixel)
        manager.visualize_split(tree_id)

    # [tree_ray_num, 2 or 3]
    interpolated_rgb = manager.images[tree_id][all_normalized_pixel[:, 0], all_normalized_pixel[:, 1], :]
    interpolated_dir = manager.dirs[tree_id][all_normalized_pixel[:, 0], all_normalized_pixel[:, 1], :]
    interpolated_origin = manager.origins[tree_id][all_normalized_pixel[:, 0], all_normalized_pixel[:, 1], :]

    result_rgb[tree_id] = interpolated_rgb
    result_dir[tree_id] = interpolated_dir
    result_origin[tree_id]= interpolated_origin
    result_leaf_id[tree_id] = torch.cat(result_leaf_id[tree_id], 0)

    # print('gen rays: subthread{} completed.'.format(tree_id))


def adjust_tree_subThread(manager: QuadTreeManager, img_i: int, result_leaf_id: torch.Tensor, loss: torch.Tensor,
                          children: List, thres: float, tree_i: QuadTree):

    img_i_idx = torch.where(result_leaf_id[:, 0] == img_i)
    img_i_leaves = result_leaf_id[img_i_idx][:, 1]
    img_i_loss = loss[img_i_idx]
    minArea = tree_i.minArea    # 细分前第i棵树的最小叶子节点面积
    for leaf_i in range(len(children)):
        leaf_i_idx = torch.where(img_i_leaves == leaf_i)
        leaf_i_loss = img_i_loss[leaf_i_idx]
        # 如果块内的平均loss大于阈值，进行一次划分
        # Implementation note 最大loss结果会如何？
        # if leaf_i_loss.mean() > thres:
        if leaf_i_loss.max() > thres:
            assert children[leaf_i].children == []
            # 只有当这个叶子节点是最底层叶子节点时才细分。不然细分的话也没什么用
            if children[leaf_i].area == minArea:
                children[leaf_i].subdivide_once()

                # 更新当前最小叶子节点面积
                if tree_i.minArea == minArea:
                    tree_i.minArea /= 4

    manager.childrens[img_i] = get_children(tree_i.root)


def node_region_mean(image, node: QuadTreeNode):
    if image is None:
        return 0.0
    x0 = max(0, math.floor(node.x0))
    x1 = min(image.shape[0], math.ceil(node.x1))
    y0 = max(0, math.floor(node.y0))
    y1 = min(image.shape[1], math.ceil(node.y1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.mean(image[x0:x1, y0:y1]))


def node_region_percentile(image, node: QuadTreeNode, percentile: float = 90.0):
    if image is None:
        return 0.0
    x0 = max(0, math.floor(node.x0))
    x1 = min(image.shape[0], math.ceil(node.x1))
    y0 = max(0, math.floor(node.y0))
    y1 = min(image.shape[1], math.ceil(node.y1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    percentile = min(max(float(percentile), 0.0), 100.0)
    return float(np.percentile(image[x0:x1, y0:y1], percentile))


def unpack_loss_stat(stat):
    if len(stat) == 2:
        loss_sum, sample_count = stat
        loss_sumsq = 0.0
    else:
        loss_sum, loss_sumsq, sample_count = stat[:3]
    return float(loss_sum), float(loss_sumsq), int(sample_count)


def loss_stat_max(stat):
    return float(stat[3]) if len(stat) >= 4 else 0.0


def loss_mean_std(loss_sum, loss_sumsq, sample_count):
    if sample_count <= 0:
        return None, 0.0
    mean_loss = loss_sum / sample_count
    variance = max(loss_sumsq / sample_count - mean_loss * mean_loss, 0.0)
    return mean_loss, math.sqrt(variance)


def dynamic_split_score(mean_loss, std_loss, max_loss, split_metric, split_std_weight):
    if mean_loss is None:
        return None
    if split_metric == 'max':
        return max_loss
    if split_metric == 'mean_std':
        return mean_loss + split_std_weight * std_loss
    return mean_loss


def subtree_has_texture_protection(node: QuadTreeNode):
    if getattr(node, 'texture_protected', False):
        return True
    return any(subtree_has_texture_protection(child) for child in node.children)


def split_high_loss_coarse_leaves(node: QuadTreeNode, leaf_stats, split_thres: float,
                                  min_area: float, max_split_depth: int,
                                  texture_img=None, texture_guided_split: bool = False,
                                  texture_only_split: bool = False,
                                  protect_texture_recovered: bool = False,
                                  split_low_loss_thres: float = 0.010,
                                  texture_thres: float = 0.30,
                                  texture_percentile: float = 90.0,
                                  split_metric: str = 'mean',
                                  split_std_weight: float = 1.0):
    """Split current coarse leaves whose observed epoch loss is high."""
    if max_split_depth <= 0:
        return 0

    if not node.children:
        stat = leaf_stats.get(id(node), (0.0, 0))
        loss_sum, loss_sumsq, sample_count = unpack_loss_stat(stat)
        mean_loss, std_loss = loss_mean_std(loss_sum, loss_sumsq, sample_count)
        max_loss = loss_stat_max(stat)
        split_score = dynamic_split_score(mean_loss, std_loss, max_loss, split_metric, split_std_weight)
        node.warmup_loss_mean = mean_loss
        node.warmup_loss_std = std_loss if mean_loss is not None else None
        texture_score = node_region_percentile(texture_img, node, texture_percentile) if texture_img is not None else 0.0
        node.texture_score = texture_score
        should_split = split_score is not None and split_score >= split_thres
        texture_should_split = (
            texture_guided_split
            and mean_loss is not None
            and (texture_only_split or mean_loss >= split_low_loss_thres)
            and texture_score >= texture_thres
        )
        if (
            (should_split or texture_should_split)
            and node.area > min_area + 0.01
        ):
            node.subdivide_once()
            node.adaptive_coarse_ratio = None
            if texture_should_split and protect_texture_recovered:
                node.texture_protected = True
                for child in node.children:
                    child.texture_protected = True
            child_count = max(len(node.children), 1)
            synthetic_count = max(sample_count // child_count, 1)
            synthetic_sum = mean_loss * synthetic_count
            synthetic_sumsq = mean_loss * mean_loss * synthetic_count
            for child in node.children:
                leaf_stats[id(child)] = (synthetic_sum, synthetic_sumsq, synthetic_count, max_loss)
            added_leaf_num = 3
            if max_split_depth > 1:
                for child in node.children:
                    added_leaf_num += split_high_loss_coarse_leaves(
                        child,
                        leaf_stats,
                        split_thres,
                        min_area,
                        max_split_depth - 1,
                        texture_img,
                        texture_guided_split,
                        texture_only_split,
                        protect_texture_recovered,
                        split_low_loss_thres,
                        texture_thres,
                        texture_percentile,
                        split_metric,
                        split_std_weight,
                    )
            return added_leaf_num
        return 0

    added_leaf_num = 0
    for child in node.children:
        added_leaf_num += split_high_loss_coarse_leaves(
            child,
            leaf_stats,
            split_thres,
            min_area,
            max_split_depth,
            texture_img,
            texture_guided_split,
            texture_only_split,
            protect_texture_recovered,
            split_low_loss_thres,
            texture_thres,
            texture_percentile,
            split_metric,
            split_std_weight,
        )
    return added_leaf_num


def prune_low_loss_subtrees(node: QuadTreeNode, leaf_stats, thres: float,
                            adaptive_coarse_ratio: bool = False,
                            coarse_ray_ratio_min: float = 0.05,
                            coarse_ray_ratio_max: float = 0.20,
                            multi_cue_prune: bool = False,
                            texture_img=None,
                            alpha_img=None,
                            prune_loss_weight: float = 1.0,
                            prune_texture_weight: float = 0.5,
                            prune_alpha_weight: float = 0.5,
                            prune_stability_weight: float = 0.0,
                            protect_texture_recovered: bool = False,
                            texture_protect_thres: float = 0.30,
                            texture_percentile: float = 90.0):
    """Return subtree loss sum/count while pruning low-loss internal nodes."""
    if not node.children:
        loss_sum, loss_sumsq, sample_count = unpack_loss_stat(leaf_stats.get(id(node), (0.0, 0)))
        mean_loss, std_loss = loss_mean_std(loss_sum, loss_sumsq, sample_count)
        node.warmup_loss_mean = mean_loss
        node.warmup_loss_std = std_loss if mean_loss is not None else None
        return loss_sum, loss_sumsq, sample_count, 0

    subtree_loss_sum = 0.0
    subtree_loss_sumsq = 0.0
    subtree_sample_count = 0
    pruned_leaf_num = 0
    descendant_leaf_num = 0
    for child in node.children:
        child_loss_sum, child_loss_sumsq, child_sample_count, child_pruned_leaf_num = prune_low_loss_subtrees(
            child,
            leaf_stats,
            thres,
            adaptive_coarse_ratio,
            coarse_ray_ratio_min,
            coarse_ray_ratio_max,
            multi_cue_prune,
            texture_img,
            alpha_img,
            prune_loss_weight,
            prune_texture_weight,
            prune_alpha_weight,
            prune_stability_weight,
            protect_texture_recovered,
            texture_protect_thres,
            texture_percentile,
        )
        subtree_loss_sum += child_loss_sum
        subtree_loss_sumsq += child_loss_sumsq
        subtree_sample_count += child_sample_count
        pruned_leaf_num += child_pruned_leaf_num
        descendant_leaf_num += len(get_children(child))

    mean_loss, std_loss = loss_mean_std(subtree_loss_sum, subtree_loss_sumsq, subtree_sample_count)
    if mean_loss is None:
        mean_loss = float('inf')
        std_loss = 0.0
    node.warmup_loss_mean = mean_loss if subtree_sample_count > 0 else None
    node.warmup_loss_std = std_loss if subtree_sample_count > 0 else None
    texture_score = node_region_percentile(texture_img, node, texture_percentile) if texture_img is not None else 0.0
    alpha_score = node_region_mean(alpha_img, node) if alpha_img is not None else 0.0
    node.texture_score = texture_score
    node.alpha_score = alpha_score
    if multi_cue_prune:
        prune_score = (
            prune_loss_weight * mean_loss
            + prune_stability_weight * std_loss
            + thres * prune_texture_weight * texture_score
            + thres * prune_alpha_weight * alpha_score
        )
    else:
        prune_score = mean_loss + prune_stability_weight * std_loss
    node.prune_score = prune_score if subtree_sample_count > 0 else None

    texture_protected_by_prior = (
        protect_texture_recovered
        and texture_img is not None
        and texture_score >= texture_protect_thres
    )
    if prune_score <= thres and not subtree_has_texture_protection(node) and not texture_protected_by_prior:
        node.children = []
        if adaptive_coarse_ratio:
            normalized_loss = 0.0 if thres <= 0 else np.clip(prune_score / thres, 0.0, 1.0)
            node.adaptive_coarse_ratio = coarse_ray_ratio_min + (
                coarse_ray_ratio_max - coarse_ray_ratio_min
            ) * normalized_loss
        else:
            node.adaptive_coarse_ratio = None
        pruned_leaf_num += max(descendant_leaf_num - 1, 0)
    else:
        node.adaptive_coarse_ratio = None

    return subtree_loss_sum, subtree_loss_sumsq, subtree_sample_count, pruned_leaf_num


def recursive_subdivide(node: QuadTreeNode, thres: float, image: torch.Tensor, cur_depth, max_depth):
    if cur_depth >= max_depth:
        return
    if node.get_error(image) < thres:
        return

    midx = (node.x0+node.x1)/2
    midy = (node.y0+node.y1)/2
    # 左上
    node1 = QuadTreeNode(node.x0, node.y0, midx, midy)
    recursive_subdivide(node1, thres, image, cur_depth+1, max_depth)
    # 左下
    node2 = QuadTreeNode(midx, node.y0, node.x1, midy)
    recursive_subdivide(node2, thres, image, cur_depth+1, max_depth)
    # 右上
    node3 = QuadTreeNode(node.x0, midy, midx, node.y1)
    recursive_subdivide(node3, thres, image, cur_depth+1, max_depth)
    # 右下
    node4 = QuadTreeNode(midx, midy, node.x1, node.y1)
    recursive_subdivide(node4, thres, image, cur_depth+1, max_depth)

    node.children = [node1, node2, node3, node4]


def get_children(node: QuadTreeNode):
    if not node.children:
        return [node]
    else:
        children = []
        for child in node.children:
            children += (get_children(child))
    return children
