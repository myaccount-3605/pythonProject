import cv2
import numpy as np
import os
#植被提取
# ============================================================
# === 配置区域：请在这里修改路径和核心参数 ===
# ============================================================

# 1. 输入的 RGB 图像路径
# 这里已经写入了你提供的路径，并加上了 r 防止 Windows 路径转义错误
INPUT_IMAGE_PATH = r'D:\pythonProject\shiyan6\test2.jpg'

# 2. 生成的分类图保存路径（建议保存为 .png 以获得无损质量）
OUTPUT_MAP_PATH = 'vegetation_classification_map3.png'

# 3. [核心参数] 植被提取严格程度阈值
# 原理：代码先计算超绿指数(ExG)，然后应用此固定阈值。
# 数值越大，提取标准越严格（被判定为植被的像素越少，绿色越少）。
# 数值越小，提取标准越宽松（被判定为植被的像素越多，绿色越多）。
# 大津法自动阈值通常在120左右。针对“植被太多”的问题，建议尝试范围：140 - 180。
# 我们默认设为一个较严格的值：150。
VEGETATION_STRICT_THRESHOLD = 160


# ============================================================


def load_image(path):
    """读取图像，兼容 JPG/PNG 和相机 RAW 格式"""
    if not os.path.exists(path):
        print(f"错误：找不到文件 {path}")
        exit()

    ext = os.path.splitext(path)[1].lower()

    # 针对 RAW 格式的特殊处理 (如果需要极致细节)
    if ext in ['.arw', '.cr2', '.nef', '.dng']:
        try:
            import rawpy
            print("检测到 RAW 格式，正在使用 rawpy 进行解码...")
            with rawpy.imread(path) as raw:
                # 使用 rawpy 的默认后处理生成 RGB 图像
                rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=False)
                # rawpy 解出来是 RGB，OpenCV 默认是 BGR，所以需要转换
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except ImportError:
            print("未安装 rawpy 库，无法处理 RAW 文件，请切换为 JPG。")
            exit()

    # 普通 JPG/PNG 处理
    print(f"正在读取标准格式图像: {path}")
    return cv2.imread(path)


def generate_vegetation_mask(img, threshold_value):
    """
    修改版：使用超绿指数 (ExG) 和手动指定的严格阈值生成植被掩膜。
    用于解决植被提取过多的问题。
    公式: ExG = 2G - R - B
    """
    print(f"正在计算超绿指数并应用严格阈值 ({threshold_value})...")

    # 1. 数据类型转换与归一化，防止计算溢出
    img_float = img.astype(np.float32) / 255.0

    # 提取颜色通道 (OpenCV 为 BGR 顺序)
    B = img_float[:, :, 0]
    G = img_float[:, :, 1]
    R = img_float[:, :, 2]

    # 2. 计算超绿指数 ExG = 2G - R - B
    # 结果是一个灰度浮点矩阵，越亮代表植被越茂密
    exg = 2 * G - R - B

    # 3. 结果归一化到 0-255 并转回 uint8 格式
    # 这步让原本的 float 矩阵可以被 OpenCV 的阈值函数处理
    exg_uint8 = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

    # 4. [修正：不再使用大津法] 应用手动固定阈值分割
    # 大于 threshold_value 的像素被设为 255（植被），小于的设为 0（非植被）
    _, mask = cv2.threshold(exg_uint8, threshold_value, 255, cv2.THRESH_BINARY)

    # 5. 形态学开运算去除微小噪点（可选，有助于得到更干净的分类图）
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def create_classification_map(mask, original_img_shape):
    """
    根据掩膜生成颜色编码的分类图。
    绿色 ([0, 255, 0]) 代表植被，黑色 ([0, 0, 0]) 代表非植被。
    """
    print("正在生成分类图...")
    # 创建全黑的 3 通道分类图，尺寸与原图一致
    cls_map = np.zeros((original_img_shape[0], original_img_shape[1], 3), dtype=np.uint8)

    # 将掩膜中为255（植被）的区域对应的分类图设为纯绿色 (OpenCV中BGR格式为 [0, 255, 0])
    cls_map[mask == 255] = [0, 255, 0]

    return cls_map


def main():
    print("=== 严格型 RGB 植被提取与分类图生成程序 ===")

    # 1. 读入图像 (输入 - 使用自定义函数)
    img = load_image(INPUT_IMAGE_PATH)

    if img is None:
        # 如果读取失败，由于自定义函数内部有exit()，一般不会走到这里
        print("错误：图像加载失败。")
        return

    print(f"图像读取成功。尺寸: {img.shape[1]}x{img.shape[0]}")

    # 2. 处理：生成严格的植被掩膜 (修正植被过多问题)
    mask = generate_vegetation_mask(img, VEGETATION_STRICT_THRESHOLD)

    # 3. 处理：生成分类图 (生成绿黑图)
    cls_map = create_classification_map(mask, img.shape)

    # 4. 保存图像 (输出 - 纯Python写入路径)
    print(f"正在保存分类图至: {OUTPUT_MAP_PATH}")
    # cv2.imwrite 用于直接保存 uint8 图像矩阵为文件
    success = cv2.imwrite(OUTPUT_MAP_PATH, cls_map)

    if success:
        print(f"✅ 成功保存分类图。绝对路径: {os.path.abspath(OUTPUT_MAP_PATH)}")
        print(f"提示：如果结果中绿色仍然太多，请尝试在配置区域将 VEGETATION_STRICT_THRESHOLD 调高（例如160或170）。")
    else:
        print("❌ 保存图像失败，请检查输出路径是否有写入权限。")

    print("\n完成。")


if __name__ == "__main__":
    main()