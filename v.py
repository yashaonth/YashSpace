"""
Webcam QR Code Scanner with Auto-Open
--------------------------------------
Scans QR codes using your laptop's webcam. If the decoded content is a URL,
it automatically opens it in your default web browser.

Install dependencies first:
    pip install opencv-python pyzbar

Note (Linux): pyzbar needs the zbar shared library.
    sudo apt-get install libzbar0
macOS:
    brew install zbar
Windows: usually bundled with the pip wheel, no extra step needed.

Run:
    python qr_scanner_autoopen.py
Press 'q' to quit.
"""

import cv2
import webbrowser
from urllib.parse import urlparse
from pyzbar.pyzbar import decode


def is_url(text):
    try:
        result = urlparse(text)
        return result.scheme in ("http", "https") and bool(result.netloc)
    except ValueError:
        return False


def scan_qr_codes():
    cap = cv2.VideoCapture(0)  # 0 = default webcam

    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    print("Scanning for QR codes... Press 'q' to quit.")
    seen_codes = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        decoded_objects = decode(frame)

        for obj in decoded_objects:
            qr_data = obj.data.decode("utf-8")
            qr_type = obj.type

            # Draw a bounding box around the QR code
            points = obj.polygon
            if len(points) == 4:
                pts = [(p.x, p.y) for p in points]
                for i in range(4):
                    cv2.line(frame, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)

            x, y, w, h = obj.rect
            cv2.putText(frame, qr_data, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # Only act once per unique code
            if qr_data not in seen_codes:
                seen_codes.add(qr_data)
                print(f"[{qr_type}] Decoded: {qr_data}")

                if is_url(qr_data):
                    print(f"  -> Opening in browser: {qr_data}")
                    webbrowser.open(qr_data)
                else:
                    print("  -> Not a URL, skipping auto-open.")

        cv2.imshow("QR Code Scanner - Press 'q' to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    scan_qr_codes()
