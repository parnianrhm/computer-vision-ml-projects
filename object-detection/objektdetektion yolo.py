#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 26 18:02:51 2026

@author: parnian
"""

import cv2 as cv
import numpy as np

#%% constants

weightsPath = ".../Daten 11/yolov7-tiny.weights" 
configPath = ".../Daten 11/yolov7-tiny.cfg"

classesNamesPath = ".../Daten 11/coco.names"

imagePath = ".../Daten 11/unten.png"

confThreshold = 0.5
nmsThreshold = 0.3

patience = 0

#%% Netzwerk laden

net = cv.dnn.readNet(
    configPath,
    weightsPath
)

#%%  Klassennamen laden

classes = []

with open(classesNamesPath) as file:
    for line in file:
        classes.append(
            line.rstrip("\n")
        )

print("Anzahl Klassen:", len(classes))

#%% Bild laden

image = cv.imread(imagePath)

if image is None:
    raise FileNotFoundError(
        "Das Testbild wurde nicht gefunden."
    )

height, width, channels = image.shape

print("Bildbreite:", width)
print("Bildhöhe:", height)
print("Kanäle:", channels)

#%% Eingabegröße als Vielfaches von 32

nW = int(width / 32)
nH = int(height / 32)

frameWidth = nW * 32
frameHeight = nH * 32

print(
    "Neue Eingabegröße:",
    frameWidth,
    "x",
    frameHeight
)

#%% Bild vorbereiten

blob = cv.dnn.blobFromImage(
    image,
    scalefactor=1 / 255,
    size=(frameWidth, frameHeight),
    swapRB=True,
    crop=False
)

print(
    "Vorbereitetes Bild hat Größe:",
    blob.shape
)

cv.imshow(
    "blob",
    blob[0, 0:3, :, :].transpose([1, 2, 0])
)

cv.waitKey(patience)

#%% Eingabe setzen

net.setInput(blob)

#%% Vorwärtsdurchlauf

output = net.forward()

print("Output shape:", output.shape)

print(
    "Gröbste Auflösung x 3 Boxes:",
    nW * nH * 3
)

summed_classes = output[:, 5:].sum(axis=1)

print(
    "Anzahl Boxen mit Klassenwahrscheinlichkeit:",
    np.count_nonzero(summed_classes > 1e-10)
)


#%% Output in Bounding Boxes umwandeln

color = (0, 255, 0)

image_all = image.copy()

boxes = []
probs = []
classIds = []


for detection in output:

    box_confidence = float(detection[4])

    if box_confidence > 0.2:

        print(
            "Box-confidence:",
            box_confidence
        )

        class_id = int(
            np.argmax(detection[5:])
        )

        class_confidence = float(
            detection[5 + class_id]
        )

        class_name = classes[class_id]

        print(
            "Class confidence {} of class {}".format(
                class_confidence,
                class_name
            )
        )

        probs.append(
            class_confidence
        )

        classIds.append(
            class_id
        )

        cx, cy, w, h = detection[:4]

        left = int(
            (cx - w / 2) * width
        )

        top = int(
            (cy - h / 2) * height
        )

        box_width = int(
            w * width
        )

        box_height = int(
            h * height
        )

        box = [
            left,
            top,
            box_width,
            box_height
        ]

        boxes.append(box)

        cv.rectangle(
            image_all,
            box,
            color,
            1
        )


cv.imshow(
    "All detections",
    image_all
)

cv.waitKey(patience)


#%% Non-Maximum Suppression

idxs = cv.dnn.NMSBoxes(
    boxes,
    probs,
    score_threshold=confThreshold,
    nms_threshold=nmsThreshold
)


#%% Ergebnis visualisieren

image_vis = image.copy()

color = (255, 255, 0)

if len(idxs) > 0:

    print("Überlebende Objekte")

    for i in idxs.flatten():

        x, y, w, h = boxes[i]

        cv.rectangle(
            image_vis,
            boxes[i],
            color,
            1
        )

        text = "{}: {:.4f}".format(
            classes[classIds[i]],
            probs[i]
        )

        cv.putText(
            img=image_vis,
            text=text,
            org=(x, y + 15),
            fontFace=cv.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=color,
            thickness=1
        )

        print(text)


cv.imshow(
    "Image",
    image_vis
)

cv.waitKey(patience)
cv.destroyAllWindows()