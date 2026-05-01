import cv2
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
# face ka frame 
def detect(gray, frame):
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Get frame width for right-side text positioning
    frame_width = frame.shape[1]

    #  Face status text
    if len(faces) > 0:
        text = "Face Detected"
        color = (0, 255, 0)
    else:
        text = "No Face Detected"
        color = (0, 0, 255)

    # Put text at top-right corner
    cv2.putText(
        frame,
        text,
        (frame_width - 250, 30),  # adjust 250 if needed
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Lower half for smile
        roi_gray = gray[y + h//2:y + h, x:x + w]
        roi_color = frame[y + h//2:y + h, x:x + w]

        roi_gray = cv2.equalizeHist(roi_gray)

        smiles = smile_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(25, 25)
        )

        # Smile text
        if len(smiles) > 0:
            cv2.putText(
                frame, "Smiling :)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA
            )
        else:
            cv2.putText(frame, "Not Smiling :(", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (0, 0, 255), 2)

    return frame

video_capture = cv2.VideoCapture(0) 
while True: 
# Captures video_capture frame by frame 
	_, frame = video_capture.read() 

	# To capture image in monochrome					 
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 
	
	# calls the detect() function	 
	canvas = detect(gray, frame) 

	# Displays the result on camera feed					 
	cv2.imshow('Video', canvas) 

	# The control breaks once q key is pressed						 
	if cv2.waitKey(1) & 0xff == ord('a'):			 
		break

if face_cascade.empty():
    print("Face cascade not loaded")

if smile_cascade.empty():
    print("Smile cascade not loaded")

# Release the capture once all the processing is done. 
video_capture.release()								 
cv2.destroyAllWindows() 