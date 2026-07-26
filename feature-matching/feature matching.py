#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 26 17:29:23 2026

@author: parnian
"""

import cv2 as cv
import numpy as np

# Trainingsbild
img_train = cv.imread("box.png", cv.IMREAD_GRAYSCALE) # SIFT arbeitet mit grayscale 

# Testbild
img_test = cv.imread("box_in_scene.png", cv.IMREAD_GRAYSCALE)

ratio_test = 0.8
ransac_threshold = 5.0
#%%

# SIFT-Detektor erstellen
sift = cv.SIFT_create()

# Keypoints und Deskriptoren berechnen
kp_train, des_train = sift.detectAndCompute(img_train, None) # detectAndCompute findet: Keypoints und erstellt Deskriptor
kp_test, des_test = sift.detectAndCompute(img_test, None)

print("Anzahl Keypoints im Trainingsbild:", len(kp_train))
print("Anzahl Keypoints im Testbild:", len(kp_test))

#print("Form der Deskriptoren im Trainingsbild:", des_train.shape)
#print("Form der Deskriptoren im Testbild:", des_test.shape)

# Keypoints visualisieren

vis_train = cv.drawKeypoints(
    img_train,
    kp_train,
    None,
    color=(0, 255, 0),
    flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

vis_test = cv.drawKeypoints(
    img_test,
    kp_test,
    None,
    color=(0, 255, 0),
    flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

cv.imshow("Trainingsbild - SIFT Keypoints", vis_train)
cv.imshow("Testbild - SIFT Keypoints", vis_test)

#%%
# Brute-Force-Matcher mit euklidischem Abstand

matcher = cv.BFMatcher(normType=cv.NORM_L2)

matches = matcher.match(
    queryDescriptors=des_train,
    trainDescriptors=des_test
)

print("Anzahl der Matches:", len(matches))

vis_match = cv.drawMatches(
    img1=img_train,
    keypoints1=kp_train,
    img2=img_test,
    keypoints2=kp_test,
    matches1to2=matches,
    outImg=None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv.imshow("Matching ohne Pruefung", vis_match)

#%%
# do the matching with cross-checking
matches_knn = matcher.knnMatch(
    queryDescriptors=des_train,
    trainDescriptors=des_test,
    k=2
)

good_matches = []

for pair in matches_knn:
    if len(pair) < 2:
        continue

    first_match = pair[0]
    second_match = pair[1]

    if first_match.distance < ratio_test * second_match.distance:
        good_matches.append(first_match)

print("Matches vor dem Ratio-Test:", len(matches_knn))
print("Matches nach dem Ratio-Test:", len(good_matches))
#%% showing the good matches

vis_good_matches = cv.drawMatches(
    img1=img_train,
    keypoints1=kp_train,
    img2=img_test,
    keypoints2=kp_test,
    matches1to2=good_matches,
    outImg=None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv.imshow("Matching mit Ratio-Test", vis_good_matches)

#%% 
if len(good_matches) < 4:
    raise ValueError(
        "Fuer die Homographie werden mindestens vier gute Matches benoetigt."
    )

train_points = cv.KeyPoint_convert(kp_train)
test_points = cv.KeyPoint_convert(kp_test)

n_good = len(good_matches)

src_pts = np.zeros((n_good, 2), dtype=np.float32)
dst_pts = np.zeros((n_good, 2), dtype=np.float32)

for i in range(n_good):
    match = good_matches[i]

    src_pts[i, :] = train_points[match.queryIdx, :]
    dst_pts[i, :] = test_points[match.trainIdx, :]

print("Form von src_pts:", src_pts.shape)
print("Form von dst_pts:", dst_pts.shape)

#%%

M, mask = cv.findHomography(
    src_pts,
    dst_pts,
    method=cv.RANSAC,
    ransacReprojThreshold=ransac_threshold
)

if M is None:
    raise RuntimeError("Die Homographie konnte nicht berechnet werden.")

print("Homographie-Matrix:")
print(M)

print("Anzahl der Inlier:", np.sum(mask))

#%%

h, w = img_train.shape

corners = np.array(
    [
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ],
    dtype=np.float32
)

transformed_corners = cv.perspectiveTransform(
    corners.reshape(1, -1, 2),
    M
)

print("Transformierte Eckpunkte:")
print(transformed_corners)
#%%
transformed_corners_int = np.int32(transformed_corners)

vis_transformation = cv.polylines(
    img_test.copy(),
    transformed_corners_int,
    isClosed=True,
    color=255,
    thickness=3
)

cv.imshow(
    "Transformation des Trainingsbildes",
    vis_transformation
)

cv.waitKey(0)
cv.destroyAllWindows()