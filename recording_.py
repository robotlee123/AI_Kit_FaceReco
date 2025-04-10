import time

from picamera2 import Picamera2, Preview
from picamera2.encoders import H264Encoder
from libcamera import Transform

picam2 = Picamera2()
picam2.start_preview(Preview.QT)
video_config = picam2.create_video_configuration(
        main={'format': 'RGB888',"size":(640,480)}, 
        transform=Transform(hflip = True, vflip = False)
        )
picam2.configure(video_config)

encoder = H264Encoder(10000000)

for time_ in range(5):
    print(time_ + 1)
    time.sleep(1)

picam2.start_and_record_video("test.mp4", duration=30)