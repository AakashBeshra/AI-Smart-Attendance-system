import cv2
print(f"✅ OpenCV version: {cv2.__version__}")

# Check if webcam works
print("\n🔍 Testing webcam access...")
cap = cv2.VideoCapture(0)
if cap.isOpened():
    print("✅ Webcam detected successfully!")
    ret, frame = cap.read()
    if ret:
        print(f"✅ Frame captured successfully: {frame.shape}")
        # Try to show a small preview (optional)
        cv2.imwrite('test_frame.jpg', frame)
        print("✅ Test frame saved as 'test_frame.jpg'")
    else:
        print("⚠️ Could not capture frame from webcam")
    cap.release()
else:
    print("⚠️ No webcam detected or access denied")
    
print("\n🎉 OpenCV installation successful!")
print("\nYou can now run: streamlit run app.py")
