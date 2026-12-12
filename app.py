from flask import Flask, Response
from picamera2 import Picamera2
from libcamera import controls
import cv2
import time

app = Flask(__name__)


# ============================================================
# CAMERA SETUP
# ============================================================

camera = Picamera2()

camera.configure(
    camera.create_video_configuration(
        main={
            "size": (1280, 720),
            "format": "RGB888"
        }
    )
)

camera.start()

# Give the camera time to initialize
time.sleep(2)


# ============================================================
# CAMERA CONTROLS
# ============================================================

camera.set_controls({

    # Continuous autofocus
    "AfMode": controls.AfModeEnum.Continuous,

    # Search the complete focus range
    "AfRange": controls.AfRangeEnum.Full,

    # Fast autofocus response
    "AfSpeed": controls.AfSpeedEnum.Fast,

    # Automatic white balance
    "AwbEnable": True,

})


# Give autofocus and auto exposure time to settle
time.sleep(3)


# ============================================================
# VIDEO FRAME GENERATOR
# ============================================================

def generate_frames():

    while True:

        # Capture frame from Camera Module 3
        frame = camera.capture_array()

        # IMPORTANT:
        #
        # Picamera2 RGB888 is stored in BGR byte order
        # for OpenCV compatibility.
        #
        # Therefore DO NOT use:
        #
        # cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        #
        # because that would swap the colors again.

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                85
            ]
        )

        if not success:
            continue

        jpeg = buffer.tobytes()

        # MJPEG frame
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: "
            + str(len(jpeg)).encode()
            + b"\r\n\r\n"
            + jpeg
            + b"\r\n"
        )


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def index():

    return """
    <!DOCTYPE html>

    <html>

    <head>

        <meta charset="UTF-8">

        <meta name="viewport"
              content="width=device-width, initial-scale=1.0">

        <title>Raspberry Pi Camera</title>

        <style>

            * {
                box-sizing: border-box;
            }

            body {
                margin: 0;
                background: #111;
                color: white;
                font-family: Arial, sans-serif;
                text-align: center;
            }

            h1 {
                margin: 25px 0 20px 0;
                font-size: 32px;
            }

            .camera-container {
                width: 90%;
                max-width: 1280px;
                margin: auto;
            }

            img {
                width: 100%;
                height: auto;
                display: block;
                border-radius: 12px;
                border: 2px solid #333;
            }

            .status {
                margin-top: 15px;
                font-size: 16px;
                color: #aaa;
            }

            .live {
                color: #00ff88;
                font-weight: bold;
            }

        </style>

    </head>


    <body>

        <h1>🍓 Raspberry Pi Camera</h1>

        <div class="camera-container">

            <img src="/video"
                 alt="Raspberry Pi Camera Stream">

        </div>

        <div class="status">

            <span class="live">● LIVE</span>
            &nbsp; Camera Module 3 &nbsp; | &nbsp; 1280×720

        </div>

    </body>

    </html>
    """


# ============================================================
# VIDEO STREAM
# ============================================================

@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ============================================================
# START FLASK
# ============================================================

if __name__ == "__main__":

    print()
    print("======================================")
    print(" Raspberry Pi Camera Server")
    print("======================================")
    print(" Camera : Camera Module 3")
    print(" Video  : 1280 x 720")
    print(" AF     : Continuous")
    print(" AF     : Full Range")
    print(" AF     : Fast")
    print(" AWB    : Automatic")
    print("======================================")
    print()

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True
    )
