from ultralytics import YOLO

def train_detector():
    model = YOLO('yolov8n.pt')
    model.train(
        data="dataset_config.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=4
    )

if __name__ == "__main__":
    train_detector()
