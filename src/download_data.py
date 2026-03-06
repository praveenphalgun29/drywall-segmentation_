import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()
api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key=api_key)

print("Downloading Dataset 1: Taping Area...")
project1 = rf.workspace("objectdetect-pu6rn").project("drywall-join-detect")
version1 = project1.version(1)
version1.download("yolov8", location="data/taping")
print("Dataset 1 downloaded successfully!")

print("\nDownloading Dataset 2: Cracks...")
project2 = rf.workspace("fyp-ny1jt").project("cracks-3ii36")
version2 = project2.version(1)
version2.download("yolov8", location="data/cracks")
print("Dataset 2 downloaded successfully!")
