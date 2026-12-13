"""
eo sensor: kamera, trafik kuralları, trafik işaretlerinin tanınması 

otonom aracın en temel görevi çevreyi tanımak: işaretler (trafik levhaları)

YOLO ?

Plan Program: veri bulma, veriyi yükleme, training, testing

kütüphanelerin kurulması 

kütüphanelerin içeriye aktarılması 


"""

# kütüphanelerin içeriye aktarılması
from ultralytics import YOLO


#modeli seç yolov8n nano modeli 
model = YOLO("yolov8n.pt")


model.train(
    data = "traffic-sign-detection/data.yaml",
    epochs = 2,
    imgsz = 640,
    batch = 16,
    name = "traffic-sign-model",
    lr0 = 0.01,
    optimizer = "SGD",
    weight_decay = 0.0005,
    momentum = 0.935,
    patience = 50,
    workers = 2,
    device = "cpu",
    save = True,
    save_period = 1,
    val = True,
    verbose = True
)
