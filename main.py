import cv2
import numpy as np
import os


def main():

    img1_path = '1.png'
    img2_path = '2.png'
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        print("错误：无法读取图像，请检查 1.png 和 2.png 是否存在于当前目录。")
        return

    print("1. 正在提取特征并进行自动特征匹配...")
    # 转换为灰度图
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)


    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)


    index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE = 1
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des2, des1, k=2)

    # 使用 Lowe's ratio test 过滤掉不好的匹配点
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    if len(good_matches) < 10:
        print("错误：匹配的特征点过少，无法计算稳定的单应性矩阵。")
        return


    src_pts = np.float32([kp2[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    print("2. 正在计算单应性矩阵并进行几何矫正...")
    # 计算单应性矩阵，使用 RANSAC 算法剔除误匹配
    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)


    h, w = img1.shape[:2]
    aligned_img2 = cv2.warpPerspective(img2, M, (w, h))
    cv2.imwrite('aligned_2_to_1.png', aligned_img2)
    print(" -> 已输出：aligned_2_to_1.png")

    print("3. 正在判断有效重叠区域并检测变化...")
    # 4. 判断两幅图像的有效重叠区域
    # 通过对全白图像进行同样的透视变换，得到有效区域的掩膜
    img2_mask = np.ones_like(gray2) * 255
    warped_mask = cv2.warpPerspective(img2_mask, M, (w, h))

    # 对掩膜进行一定程度的腐蚀，避免拼接边缘产生的黑边被误认为变化区域
    kernel_mask = np.ones((5, 5), np.uint8)
    warped_mask = cv2.erode(warped_mask, kernel_mask, iterations=2)


    aligned_gray2 = cv2.cvtColor(aligned_img2, cv2.COLOR_BGR2GRAY)
    blur1 = cv2.GaussianBlur(gray1, (5, 5), 0)
    blur2 = cv2.GaussianBlur(aligned_gray2, (5, 5), 0)


    diff = cv2.absdiff(blur1, blur2)

    # 固定阈值二值化（阈值设定为 30，可根据你的实际照片亮度进行微调）
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    # 仅保留有效重叠区域内的变化
    thresh = cv2.bitwise_and(thresh, thresh, mask=warped_mask)


    kernel = np.ones((5, 5), np.uint8)
    change_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    cv2.imwrite('change_mask.png', change_mask)
    print(" -> 已输出：change_mask.png")

    print("4. 正在生成最终的对比结果图...")

    change_result = img1.copy()


    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 500:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            cv2.rectangle(change_result, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)

    cv2.imwrite('change_result.png', change_result)
    print(" -> 已输出：change_result.png")
    print("全部流程执行完毕！请检查生成的 3 张图片。")


if __name__ == '__main__':
    main()