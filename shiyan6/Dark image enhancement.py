import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 配置：请在这里修改你的图片路径
# 建议：找一张有微弱光线但整体很暗的 JPG/PNG 图片测试效果最好
# IMAGE_PATH = 'D:\pythonProject\shiyan6\test.jpg'
IMAGE_PATH = r'D:\pythonProject\shiyan6\2.jpg'
SAVE_OUTPUT = True  # 是否保存增强后的结果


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
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except ImportError:
            print("未安装 rawpy 库，无法处理 RAW 文件，请切换为 JPG。")
            exit()

    # 普通 JPG/PNG 处理
    return cv2.imread(path)


def denoise_image(img):
    """基础去噪：任何暗光增强的第一步必须是去噪，否则会成倍放大噪点"""
    print("正在进行基础去噪 (fastNlMeans)... 请稍候...")
    # 使用 OpenCV 的快速非局部均值去噪，针对彩色图像
    # h 控制去噪强度，越高越平滑但细节越少
    denoised = cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21)
    return denoised


# ==========================================
# 方法 1：基础数字增强 (伽马校正)
# 原理：非线性调整，拉高暗部，对亮部抑制，最自然的基础提亮。
# ==========================================
def enhance_gamma(img, gamma=0.4):
    """
    gamma < 1: 提亮暗部
    gamma > 1: 变暗
    """
    print(f"方法1：应用伽马校正 (gamma={gamma})...")
    # 建立查找表以加快处理速度
    look_up_table = np.empty((1, 256), np.uint8)
    for i in range(256):
        look_up_table[0, i] = np.clip(pow(i / 255.0, gamma) * 255.0, 0, 255)

    enhanced = cv2.LUT(img, look_up_table)
    return enhanced


# ==========================================
# 方法 2：经典数学算法 (CLAHE)
# 原理：限制对比度自适应直方图均衡化。
# 在 LAB 颜色空间仅对亮度通道 L 进行增强，避免偏色。
# ==========================================
def enhance_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    print("方法2：应用 CLAHE (局部直方图均衡化)...")
    # 1. BGR 转 LAB
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 2. 创建 CLAHE 对象并应用到 L 通道
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)

    # 3. 合并通道并转回 BGR
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return enhanced


# ==========================================
# 方法 3： Retinex 理论增强 (伪去雾法)
# 原理：基于数学模型，认为图像=照度*反射率。
# 这里使用单尺度 Retinex (SSR) 的简化版本。
# ==========================================
def enhance_retinex_pseudo(img, sigma=100):
    print("方法3：应用 Retinex (伪去雾/SSR 简化版)...")
    img_float = img.astype(np.float64) + 1.0  # 避免 log(0)

    # 1. 计算高斯模糊 (照度分量)
    blurred = cv2.GaussianBlur(img_float, (0, 0), sigma)

    # 2. Retinex 公式: Reflectance = log(I) - log(L)
    # 在 log 空间进行减法，等同于空间域的除法
    retinex = np.log10(img_float) - np.log10(blurred)

    # 3. 归一化到 0-255 并转回 uint8
    res_img = np.zeros_like(retinex)
    for i in range(3):  # BGR 三通道独立归一化
        res_img[:, :, i] = cv2.normalize(retinex[:, :, i], None, 0, 255, cv2.NORM_MINMAX)

    enhanced = np.clip(res_img, 0, 255).astype(np.uint8)
    return enhanced


def plot_results(original, g, c, r):
    """使用 Matplotlib 并排显示结果"""
    plt.figure(figsize=(16, 9))

    titles = ['1. Original', '2. Gamma (0.4)', '3. CLAHE (Adaptive HE)', '4. Retinex (SSR)']
    images = [original, g, c, r]

    for i in range(4):
        plt.subplot(2, 2, i + 1)
        # Matplotlib 使用 RGB，OpenCV 使用 BGR，需要转换
        plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        plt.title(titles[i])
        plt.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("=== 暗光图像增强综合测试 ===")

    # 0. 读取和预处理
    raw_img = load_image(IMAGE_PATH)

    # 暗光增强前，强烈建议先去噪
    img_working = denoise_image(raw_img)
    # 也可以选择不去噪直接跑，对比一下，区别非常大
    # img_working = raw_img.copy()

    # 1. 运行各种增强方法
    res_gamma = enhance_gamma(img_working, gamma=0.4)
    res_clahe = enhance_clahe(img_working, clip_limit=3.0)  # clip_limit 越高对比度越强
    res_retinex = enhance_retinex_pseudo(img_working, sigma=80)

    # 2. 结果可视化
    print("增强完成，正在生成对比图...")
    plot_results(raw_img, res_gamma, res_clahe, res_retinex)

    # 3. 保存结果 (可选)
    if SAVE_OUTPUT:
        base_name = os.path.splitext(IMAGE_PATH)[0]
        cv2.imwrite(f"{base_name}_gamma.jpg", res_gamma)
        cv2.imwrite(f"{base_name}_clahe.jpg", res_clahe)
        cv2.imwrite(f"{base_name}_retinex.jpg", res_retinex)
        print(f"结果已保存至 {os.path.dirname(os.path.abspath(IMAGE_PATH))}")

    print("完成。")