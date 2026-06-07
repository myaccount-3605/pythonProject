# 导入 OpenCV 库，用于图像读取、特征提取、图像配准、形态学处理等
import cv2

# 导入 NumPy 库，用于数组和矩阵计算
import numpy as np

# 导入 Matplotlib，用于显示实验结果图像
import matplotlib.pyplot as plt

# 导入 os 库，用于创建输出文件夹和拼接文件路径
import os


def read_rgb(path):
    """
    读取图像，并将 OpenCV 默认的 BGR 格式转换为 RGB 格式。

    参数：
        path: 图像路径，例如 "1.png"

    返回：
        img_rgb: RGB 格式图像
    """

    # 使用 OpenCV 读取图像
    # 注意：cv2.imread 读入的图像默认是 BGR 通道顺序
    img = cv2.imread(path)

    # 如果图像读取失败，则报错
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")

    # 将 BGR 图像转换为 RGB 图像
    # 因为 Matplotlib 显示图像时使用 RGB 顺序
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def register_image_orb(img1_rgb, img2_rgb):
    """
    使用 ORB 特征点完成两幅 RGB 图像的自动匹配与配准。

    本函数的作用：
        1. 将两幅 RGB 图像转换为灰度图
        2. 提取 ORB 特征点和描述子
        3. 进行特征点匹配
        4. 使用 RANSAC 估计单应性矩阵
        5. 将 img2 配准到 img1 的坐标系下
        6. 计算两幅图像的真实重叠区域

    参数：
        img1_rgb: 第一幅图像，作为参考图像
        img2_rgb: 第二幅图像，作为待配准图像

    返回：
        aligned_img2: 配准后的第二幅图像
        overlap_mask: 两幅图像的重叠区域掩膜
        H: 从 img2 到 img1 的单应性矩阵
        match_vis: 特征匹配可视化图像
    """

    # 将 RGB 图像转换为灰度图
    # 特征点提取通常在灰度图上进行
    gray1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)

    # 创建 ORB 特征检测器
    # nfeatures=8000 表示最多提取 8000 个特征点
    # 特征点越多，匹配成功概率越高，但计算量也会增加
    orb = cv2.ORB_create(nfeatures=8000)

    # 分别检测两幅图像的关键点和描述子
    # kp1/kp2 是关键点列表
    # des1/des2 是对应关键点的二进制描述子
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    # 如果某一幅图像没有检测到足够特征，则无法完成匹配
    if des1 is None or des2 is None:
        raise RuntimeError("特征点太少，无法自动匹配。")

    # 创建暴力匹配器 BFMatcher
    # ORB 描述子是二进制描述子，因此使用 NORM_HAMMING 距离
    # crossCheck=False 表示不强制双向一致匹配，后面使用 KNN + Ratio Test 筛选
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # 使用 KNN 匹配
    # 对 img1 中的每个特征点，在 img2 中寻找最相似的两个匹配点
    matches = matcher.knnMatch(des1, des2, k=2)

    # 用于保存筛选后的优质匹配点
    good_matches = []

    # Lowe Ratio Test
    # 如果最近邻匹配明显优于第二近邻匹配，则认为该匹配较可靠
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    # 输出特征点和有效匹配点数量
    print("图像1特征点数量:", len(kp1))
    print("图像2特征点数量:", len(kp2))
    print("有效匹配点数量:", len(good_matches))

    # 单应性矩阵至少需要 4 对匹配点
    # 这里设置为 10，是为了保证 RANSAC 估计更稳定
    if len(good_matches) < 10:
        raise RuntimeError("有效匹配点过少，无法估计单应性矩阵。")

    # 提取参考图像 img1 中的匹配点坐标
    # queryIdx 表示 img1 中的特征点索引
    pts1 = np.float32(
        [kp1[m.queryIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    # 提取待配准图像 img2 中的匹配点坐标
    # trainIdx 表示 img2 中的特征点索引
    pts2 = np.float32(
        [kp2[m.trainIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    # 使用 RANSAC 方法估计单应性矩阵 H
    # H 描述的是从 img2 坐标系到 img1 坐标系的投影变换关系
    # RANSAC 可以剔除错误匹配点，提高配准鲁棒性
    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)

    # 如果 H 为空，说明矩阵估计失败
    if H is None:
        raise RuntimeError("单应性矩阵估计失败。")

    # 获取参考图像 img1 的高度和宽度
    h1, w1 = img1_rgb.shape[:2]

    # 使用单应性矩阵 H 将 img2 投影变换到 img1 的坐标系下
    # 输出图像大小设置为 img1 的大小
    aligned_img2 = cv2.warpPerspective(img2_rgb, H, (w1, h1))

    # ---------------------------------------------------------
    # 计算两幅图像的有效重叠区域
    # ---------------------------------------------------------

    # 为 img2 创建一个全白掩膜
    # 白色区域表示 img2 原本的有效图像范围
    mask2 = np.ones(img2_rgb.shape[:2], dtype=np.uint8) * 255

    # 对 img2 的掩膜使用同样的单应性矩阵进行投影变换
    # 得到 img2 配准到 img1 后的有效覆盖区域
    aligned_mask2 = cv2.warpPerspective(mask2, H, (w1, h1))

    # img1 自身全部区域都是有效区域，因此创建一个全白掩膜
    mask1 = np.ones(img1_rgb.shape[:2], dtype=np.uint8) * 255

    # 两幅图真正的重叠区域 = img1 有效区域 ∩ 配准后 img2 有效区域
    # 后续变化检测只在这个区域内进行，避免非重叠区域被误判为变化
    overlap_mask = cv2.bitwise_and(mask1, aligned_mask2)

    # ---------------------------------------------------------
    # 生成特征匹配可视化图
    # ---------------------------------------------------------

    # 将前 80 个优质匹配点画出来，用于观察图像匹配效果
    match_vis = cv2.drawMatches(
        img1_rgb,
        kp1,
        img2_rgb,
        kp2,
        good_matches[:80],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return aligned_img2, overlap_mask, H, match_vis


def detect_change(img1_rgb, aligned_img2_rgb, overlap_mask, threshold=35, min_area=300):
    """
    在两幅图像的重叠区域内进行变化检测。

    本函数的作用：
        1. 计算两幅图像的 RGB 欧氏距离差异
        2. 只保留重叠区域内的差异
        3. 使用阈值分割得到初始变化区域
        4. 使用形态学操作去除噪声
        5. 使用连通区域分析删除小斑块
        6. 将变化区域用红色叠加到原图上

    参数：
        img1_rgb: 参考图像
        aligned_img2_rgb: 配准后的第二幅图像
        overlap_mask: 两幅图像的重叠区域
        threshold: 差异阈值，越小越敏感
        min_area: 最小变化区域面积，小于该值的区域会被去除

    返回：
        diff: RGB 差异图
        change_mask: 二值变化掩膜
        result: 红色标注变化区域后的结果图
    """

    # 将 uint8 图像转换为 float32
    # 避免 RGB 相减时出现数据溢出问题
    img1_f = img1_rgb.astype(np.float32)
    img2_f = aligned_img2_rgb.astype(np.float32)

    # 计算 RGB 三通道欧氏距离差异
    # 公式：
    # diff = sqrt((R1-R2)^2 + (G1-G2)^2 + (B1-B2)^2)
    # 差异值越大，说明两个时相在该像素处变化越明显
    diff = np.sqrt(np.sum((img1_f - img2_f) ** 2, axis=2))

    # 将差异值限制到 0-255 范围，并转换为 uint8 图像
    diff = np.clip(diff, 0, 255).astype(np.uint8)

    # 非重叠区域不具有比较意义
    # 因此将非重叠区域的差异值设为 0
    diff[overlap_mask == 0] = 0

    # 对差异图进行阈值分割
    # 大于 threshold 的像素被认为是变化区域
    _, change_mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    # 再次确保只保留重叠区域内的变化检测结果
    change_mask[overlap_mask == 0] = 0

    # 创建 5×5 的形态学卷积核
    # 核越大，去噪和平滑效果越明显，但可能损失小目标
    kernel = np.ones((5, 5), np.uint8)

    # 形态学开运算：
    # 先腐蚀后膨胀，用于去除孤立小噪声点
    change_mask = cv2.morphologyEx(
        change_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # 形态学闭运算：
    # 先膨胀后腐蚀，用于填补变化区域内部的小孔洞
    change_mask = cv2.morphologyEx(
        change_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # ---------------------------------------------------------
    # 连通区域分析，去除面积过小的变化斑块
    # ---------------------------------------------------------

    # connectedComponentsWithStats 会给每个连通区域编号，并统计面积、外接框等信息
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        change_mask,
        connectivity=8
    )

    # 创建一个空白掩膜，用来保存筛选后的变化区域
    clean_mask = np.zeros_like(change_mask)

    # 从 1 开始遍历，因为 0 代表背景区域
    for i in range(1, num_labels):

        # 获取当前连通区域的面积
        area = stats[i, cv2.CC_STAT_AREA]

        # 如果面积大于等于 min_area，则保留该变化区域
        if area >= min_area:
            clean_mask[labels == i] = 255

    # 更新变化掩膜
    change_mask = clean_mask

    # ---------------------------------------------------------
    # 将变化区域以红色半透明方式叠加显示
    # ---------------------------------------------------------

    # 复制参考图像作为结果底图
    result = img1_rgb.copy()

    # 创建一幅纯红色图像
    # RGB 中红色通道为 255，绿色和蓝色为 0
    red = np.zeros_like(img1_rgb)
    red[:, :, 0] = 255

    # 设置红色叠加透明度
    alpha = 0.55

    # 找到变化区域对应的像素位置
    mask_bool = change_mask > 0

    # 在变化区域内进行红色半透明叠加
    result[mask_bool] = (
        result[mask_bool] * (1 - alpha) + red[mask_bool] * alpha
    ).astype(np.uint8)

    # ---------------------------------------------------------
    # 绘制变化区域边界
    # ---------------------------------------------------------

    # 从二值变化掩膜中提取轮廓
    contours, _ = cv2.findContours(
        change_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # OpenCV 绘制轮廓使用 BGR 格式，因此先转换为 BGR
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    # 在变化区域边界绘制红色轮廓
    # BGR 中红色为 (0, 0, 255)
    cv2.drawContours(result_bgr, contours, -1, (0, 0, 255), 2)

    # 再转回 RGB 格式，方便 Matplotlib 显示
    result = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

    return diff, change_mask, result


def save_rgb(path, img_rgb):
    """
    保存 RGB 图像。

    OpenCV 保存图像时默认使用 BGR 格式，
    因此保存前需要将 RGB 转换为 BGR。
    """

    cv2.imwrite(path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


def show_all(img1, img2, aligned_img2, overlap_mask, diff, change_mask, result, match_vis):
    """
    显示所有实验结果。

    包括：
        1. 原始参考图像
        2. 原始待配准图像
        3. 配准后的第二幅图像
        4. 重叠区域
        5. 差异图
        6. 变化检测结果
        7. ORB 特征匹配图
    """

    # 创建一个 18×12 英寸的画布
    plt.figure(figsize=(18, 12))

    # 显示第一幅图像
    plt.subplot(2, 3, 1)
    plt.imshow(img1)
    plt.title("1.png Reference Image")
    plt.axis("off")

    # 显示第二幅原始图像
    plt.subplot(2, 3, 2)
    plt.imshow(img2)
    plt.title("2.png Original Image")
    plt.axis("off")

    # 显示配准后的第二幅图像
    plt.subplot(2, 3, 3)
    plt.imshow(aligned_img2)
    plt.title("2.png Registered to 1.png")
    plt.axis("off")

    # 显示两幅图像的重叠区域
    plt.subplot(2, 3, 4)
    plt.imshow(overlap_mask, cmap="gray")
    plt.title("Overlap Area")
    plt.axis("off")

    # 显示 RGB 差异图
    plt.subplot(2, 3, 5)
    plt.imshow(diff, cmap="gray")
    plt.title("Difference Map")
    plt.axis("off")

    # 显示最终变化检测结果
    plt.subplot(2, 3, 6)
    plt.imshow(result)
    plt.title("Change Detection Result")
    plt.axis("off")

    # 自动调整子图布局
    plt.tight_layout()

    # 显示图像
    plt.show()

    # 单独显示特征匹配图
    plt.figure(figsize=(16, 8))
    plt.imshow(match_vis)
    plt.title("ORB Feature Matching")
    plt.axis("off")
    plt.show()


def main():
    """
    主函数。

    整体流程：
        1. 设置输入图像路径
        2. 创建输出文件夹
        3. 读取两幅 RGB 图像
        4. 使用 ORB 进行自动匹配和配准
        5. 计算重叠区域
        6. 在重叠区域内进行变化检测
        7. 保存和显示实验结果
    """

    # 输入图像路径
    # 1.png 是参考图像
    # 2.png 是待配准图像
    image1_path = "1.png"
    image2_path = "2.png"

    # 设置输出文件夹名称
    output_dir = "output_change_detection"

    # 如果输出文件夹不存在，则自动创建
    os.makedirs(output_dir, exist_ok=True)

    # 读取两幅 RGB 图像
    img1 = read_rgb(image1_path)
    img2 = read_rgb(image2_path)

    # 打印图像读取信息
    print("读取图像完成")
    print("1.png 尺寸:", img1.shape)
    print("2.png 尺寸:", img2.shape)

    # 对第二幅图像进行自动配准
    # aligned_img2 是配准后的 2.png
    # overlap_mask 是两幅图像的重叠区域
    # H 是单应性矩阵
    # match_vis 是特征匹配可视化结果
    aligned_img2, overlap_mask, H, match_vis = register_image_orb(img1, img2)

    # 打印配准结果
    print("配准完成")
    print("单应性矩阵 H:")
    print(H)

    # 进行变化检测
    # threshold 控制变化检测灵敏度
    # min_area 控制保留的最小变化区域面积
    diff, change_mask, result = detect_change(
        img1,
        aligned_img2,
        overlap_mask,
        threshold=35,
        min_area=300
    )

    # 保存配准后的第二幅图像
    save_rgb(os.path.join(output_dir, "aligned_2_to_1.png"), aligned_img2)

    # 保存重叠区域掩膜
    cv2.imwrite(os.path.join(output_dir, "overlap_mask.png"), overlap_mask)

    # 保存差异图
    cv2.imwrite(os.path.join(output_dir, "difference_map.png"), diff)

    # 保存二值变化掩膜
    cv2.imwrite(os.path.join(output_dir, "change_mask.png"), change_mask)

    # 保存红色叠加后的变化检测结果
    save_rgb(os.path.join(output_dir, "change_result.png"), result)

    # 保存特征匹配图
    save_rgb(os.path.join(output_dir, "feature_matching.png"), match_vis)

    # 显示所有实验结果
    show_all(
        img1,
        img2,
        aligned_img2,
        overlap_mask,
        diff,
        change_mask,
        result,
        match_vis
    )

    # 打印完成信息
    print("全部完成，结果保存在:", output_dir)


# Python 程序入口
# 当直接运行该脚本时，会执行 main() 函数
if __name__ == "__main__":
    main()