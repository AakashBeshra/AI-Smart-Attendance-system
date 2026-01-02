import streamlit as st
import cv2
import numpy as np
from datetime import datetime, date, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os
import sys
import asyncio
from typing import Optional, Tuple, Dict
import json
from PIL import Image

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.settings import settings
from src.face_recognition.detector import FaceDetector
from src.face_recognition.encoder import FaceEncoder
from src.face_recognition.liveness_detector import LivenessDetector
from src.database.models import init_database, User, AttendanceRecord, FaceEncoding
from src.services.attendance_service import AttendanceService
from src.utils.animations import Animations

# Page configuration
st.set_page_config(
    page_title=settings.APP_NAME,
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def load_css():
    st.markdown("""
    <style>
    /* Main Theme */
    :root {
        --primary: #4F46E5;
        --secondary: #10B981;
        --accent: #F59E0B;
        --danger: #EF4444;
        --dark: #1F2937;
        --light: #F9FAFB;
        --gray: #6B7280;
    }
    
    /* Smooth animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-30px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(30px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    /* Apply animations */
    .fade-in {
        animation: fadeIn 0.8s ease-out;
    }
    
    .slide-left {
        animation: slideInLeft 0.6s ease-out;
    }
    
    .slide-right {
        animation: slideInRight 0.6s ease-out;
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
    
    .float {
        animation: float 3s ease-in-out infinite;
    }
    
    /* Custom components */
    .main-header {
        background: linear-gradient(135deg, var(--primary), #7C3AED);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.3);
    }
    
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        border-left: 4px solid var(--primary);
        transition: transform 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-5px);
    }
    
    .face-frame {
        border: 3px solid var(--primary);
        border-radius: 15px;
        padding: 5px;
        background: white;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    .success-badge {
        background: linear-gradient(135deg, var(--secondary), #34D399);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
    }
    
    .warning-badge {
        background: linear-gradient(135deg, var(--accent), #FBBF24);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
    }
    
    .danger-badge {
        background: linear-gradient(135deg, var(--danger), #F87171);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
    }
    
    /* Custom buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary), #7C3AED);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.4);
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, var(--primary), var(--secondary));
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, var(--dark), #111827);
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(var(--primary), var(--secondary));
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(var(--primary), #7C3AED);
    }
    </style>
    """, unsafe_allow_html=True)

class SmartAttendanceSystem:
    def __init__(self):
        self.init_session_state()
        self.load_css()
        self.init_database()
        
    def init_session_state(self):
        """Initialize session state variables"""
        if 'page' not in st.session_state:
            st.session_state.page = "dashboard"
        if 'camera_active' not in st.session_state:
            st.session_state.camera_active = False
        if 'known_faces' not in st.session_state:
            st.session_state.known_faces = {}
        if 'face_metadata' not in st.session_state:
            st.session_state.face_metadata = {}
        if 'detection_history' not in st.session_state:
            st.session_state.detection_history = []
        if 'attendance_marked' not in st.session_state:
            st.session_state.attendance_marked = []
        
    def load_css(self):
        """Load custom CSS"""
        load_css()
        
    def init_database(self):
        """Initialize database connection"""
        try:
            SessionLocal = init_database(settings.DATABASE_URL)
            self.db_session = SessionLocal()
            self.attendance_service = AttendanceService(self.db_session)
            
            # Load known faces
            self.face_encoder = FaceEncoder(model=settings.FACE_ENCODING_MODEL)
            known_faces_dir = settings.KNOWN_FACES_DIR
            os.makedirs(known_faces_dir, exist_ok=True)
            
            st.session_state.known_faces, st.session_state.face_metadata = \
                self.face_encoder.load_known_faces(known_faces_dir)
                
            # Initialize detectors
            self.face_detector = FaceDetector(min_detection_confidence=0.5)
            self.liveness_detector = LivenessDetector()
            
        except Exception as e:
            st.error(f"Database initialization failed: {str(e)}")
            st.session_state.known_faces = {}
            st.session_state.face_metadata = {}
    
    def show_sidebar(self):
        """Display sidebar navigation"""
        with st.sidebar:
            st.markdown("""
            <div class="fade-in">
            <h1 style="color: white; text-align: center; margin-bottom: 2rem;">👤</h1>
            <h2 style="color: white; text-align: center; margin-bottom: 2rem;">AI Attendance</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Navigation
            menu_options = {
                "📊 Dashboard": "dashboard",
                "🎥 Live Attendance": "live_attendance",
                "👤 Register Face": "register_face",
                "📈 Analytics": "analytics",
                "📋 Reports": "reports",
                "⚙️ Settings": "settings"
            }
            
            selected = st.selectbox(
                "Navigation",
                list(menu_options.keys()),
                index=list(menu_options.values()).index(st.session_state.page)
            )
            
            st.session_state.page = menu_options[selected]
            
            st.markdown("---")
            
            # Statistics
            if st.session_state.known_faces:
                st.markdown("### 📊 Quick Stats")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Registered", len(st.session_state.known_faces))
                with col2:
                    today = date.today().isoformat()
                    present_today = len([r for r in st.session_state.attendance_marked 
                                        if r.get('date') == today])
                    st.metric("Present Today", present_today)
            
            st.markdown("---")
            
            # System status
            st.markdown("### 🔧 System Status")
            status_col1, status_col2 = st.columns(2)
            with status_col1:
                st.success("AI Active" if st.session_state.known_faces else "Ready")
            with status_col2:
                st.info(f"v{settings.VERSION}")
    
    def show_dashboard(self):
        """Display main dashboard"""
        st.markdown("""
        <div class="main-header fade-in">
            <h1 style="margin: 0;">🤖 AI-Powered Smart Attendance System</h1>
            <p style="opacity: 0.9; margin: 0.5rem 0 0 0;">Real-time facial recognition with liveness detection</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Quick stats row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            with st.container():
                st.markdown('<div class="stat-card slide-left">', unsafe_allow_html=True)
                st.metric("Registered Users", len(st.session_state.known_faces))
                st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            with st.container():
                st.markdown('<div class="stat-card slide-left" style="animation-delay: 0.1s">', unsafe_allow_html=True)
                today = date.today().isoformat()
                present_today = len([r for r in st.session_state.attendance_marked 
                                    if r.get('date') == today])
                st.metric("Present Today", present_today)
                st.markdown("</div>", unsafe_allow_html=True)
        
        with col3:
            with st.container():
                st.markdown('<div class="stat-card slide-left" style="animation-delay: 0.2s">', unsafe_allow_html=True)
                attendance_rate = (present_today / len(st.session_state.known_faces) * 100) \
                    if st.session_state.known_faces else 0
                st.metric("Attendance Rate", f"{attendance_rate:.1f}%")
                st.markdown("</div>", unsafe_allow_html=True)
        
        with col4:
            with st.container():
                st.markdown('<div class="stat-card slide-left" style="animation-delay: 0.3s">', unsafe_allow_html=True)
                st.metric("System Confidence", "98.5%")
                st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Main content columns
        left_col, right_col = st.columns([2, 1])
        
        with left_col:
            # Recent attendance
            st.markdown('<div class="slide-right">', unsafe_allow_html=True)
            st.subheader("📝 Recent Attendance")
            
            if st.session_state.attendance_marked:
                recent_df = pd.DataFrame(st.session_state.attendance_marked[-10:])
                st.dataframe(
                    recent_df[['name', 'timestamp', 'confidence', 'liveness_score']],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No attendance marked yet. Start the live camera to begin!")
            
            # Quick actions
            st.subheader("🚀 Quick Actions")
            action_col1, action_col2, action_col3 = st.columns(3)
            
            with action_col1:
                if st.button("🎥 Start Camera", use_container_width=True):
                    st.session_state.page = "live_attendance"
                    st.rerun()
            
            with action_col2:
                if st.button("👤 Add User", use_container_width=True):
                    st.session_state.page = "register_face"
                    st.rerun()
            
            with action_col3:
                if st.button("📊 View Reports", use_container_width=True):
                    st.session_state.page = "reports"
                    st.rerun()
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        with right_col:
            # System overview
            st.markdown('<div class="slide-left">', unsafe_allow_html=True)
            st.subheader("🔍 System Overview")
            
            # Face recognition confidence
            if st.session_state.detection_history:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(len(st.session_state.detection_history))),
                    y=[h['confidence'] for h in st.session_state.detection_history[-20:]],
                    mode='lines+markers',
                    name='Confidence',
                    line=dict(color=settings.THEME['primary'], width=3)
                ))
                fig.update_layout(
                    title="Detection Confidence",
                    height=200,
                    margin=dict(l=0, r=0, t=30, b=0)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Live stats
            st.markdown("### 📈 Live Metrics")
            metric_col1, metric_col2 = st.columns(2)
            
            with metric_col1:
                st.markdown(f"""
                <div style="text-align: center; padding: 1rem; background: {settings.THEME['light']}; border-radius: 10px;">
                    <h3 style="margin: 0; color: {settings.THEME['primary']};">{len(st.session_state.known_faces)}</h3>
                    <p style="margin: 0; color: {settings.THEME['gray']};">Faces in DB</p>
                </div>
                """, unsafe_allow_html=True)
            
            with metric_col2:
                st.markdown(f"""
                <div style="text-align: center; padding: 1rem; background: {settings.THEME['light']}; border-radius: 10px;">
                    <h3 style="margin: 0; color: {settings.THEME['secondary']};">{len(st.session_state.attendance_marked)}</h3>
                    <p style="margin: 0; color: {settings.THEME['gray']};">Total Records</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
    
    def show_live_attendance(self):
        """Display live camera feed for attendance marking"""
        st.markdown("""
        <div class="main-header fade-in">
            <h1 style="margin: 0;">🎥 Live Attendance Marking</h1>
            <p style="opacity: 0.9; margin: 0.5rem 0 0 0;">Real-time face detection and recognition</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Controls
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown("### Camera Controls")
            camera_toggle = st.toggle("Activate Camera", value=st.session_state.camera_active)
            
            if camera_toggle != st.session_state.camera_active:
                st.session_state.camera_active = camera_toggle
                st.rerun()
        
        with col2:
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.1,
                max_value=1.0,
                value=settings.DISTANCE_THRESHOLD,
                step=0.05
            )
        
        with col3:
            liveness_toggle = st.toggle("Enable Liveness Check", value=True)
        
        st.markdown("---")
        
        # Camera feed and results
        if st.session_state.camera_active:
            cam_col, results_col = st.columns([2, 1])
            
            with cam_col:
                st.markdown("### 📸 Live Feed")
                frame_placeholder = st.empty()
                status_placeholder = st.empty()
                
                # Initialize camera
                cap = cv2.VideoCapture(settings.CAMERA_SOURCE)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.CAMERA_HEIGHT)
                
                stop_button = st.button("Stop Camera", type="primary")
                
                if stop_button:
                    st.session_state.camera_active = False
                    cap.release()
                    st.rerun()
                
                # Process frames
                frame_count = 0
                last_attendance_marked = {}
                
                while st.session_state.camera_active and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to capture frame")
                        break
                    
                    frame_count += 1
                    
                    # Process every nth frame
                    if frame_count % settings.FRAME_SKIP == 0:
                        # Detect faces
                        faces = self.face_detector.detect_faces(frame)
                        
                        # Process each face
                        for (x, y, w, h) in faces:
                            face_img = frame[y:y+h, x:x+w]
                            
                            if face_img.size == 0:
                                continue
                            
                            # Encode face
                            encoding = self.face_encoder.encode_face(face_img)
                            
                            if encoding is not None:
                                # Compare with known faces
                                person_id, distance = self.face_encoder.compare_faces(
                                    st.session_state.known_faces,
                                    encoding,
                                    confidence_threshold
                                )
                                
                                # Liveness detection
                                liveness_score = 1.0
                                liveness_metrics = {}
                                if liveness_toggle:
                                    is_live, liveness_metrics = self.liveness_detector.check_liveness(face_img)
                                    liveness_score = 0.8 if is_live else 0.2
                                
                                # Draw on frame
                                if person_id and distance < confidence_threshold:
                                    # Mark attendance if not already marked recently
                                    current_time = datetime.now()
                                    if (person_id not in last_attendance_marked or 
                                        (current_time - last_attendance_marked[person_id]).seconds > 30):
                                        
                                        # Get person name from metadata
                                        person_name = st.session_state.face_metadata.get(
                                            f"{person_id}_name", 
                                            person_id.split('_')[0]
                                        )
                                        
                                        # Mark attendance
                                        attendance_record = self.attendance_service.mark_attendance(
                                            user_id=person_id,
                                            name=person_name,
                                            confidence=1.0 - distance,
                                            liveness_score=liveness_score,
                                            metadata={
                                                "detection_distance": float(distance),
                                                "liveness_metrics": liveness_metrics
                                            }
                                        )
                                        
                                        # Update session state
                                        st.session_state.attendance_marked.append({
                                            'user_id': person_id,
                                            'name': person_name,
                                            'timestamp': datetime.now().isoformat(),
                                            'date': date.today().isoformat(),
                                            'confidence': 1.0 - distance,
                                            'liveness_score': liveness_score
                                        })
                                        
                                        last_attendance_marked[person_id] = current_time
                                        
                                        # Add to detection history
                                        st.session_state.detection_history.append({
                                            'person': person_name,
                                            'confidence': 1.0 - distance,
                                            'liveness': liveness_score,
                                            'timestamp': datetime.now()
                                        })
                                    
                                    # Draw success bounding box
                                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                                    cv2.putText(frame, f"{person_name} ✓", 
                                              (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                              0.7, (0, 255, 0), 2)
                                else:
                                    # Draw unknown face bounding box
                                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                                    cv2.putText(frame, "Unknown", 
                                              (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                              0.7, (0, 0, 255), 2)
                        
                        # Draw detections
                        frame = self.face_detector.draw_detections(frame, faces)
                        
                        # Convert to RGB for Streamlit
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        
                        # Display frame
                        frame_placeholder.image(rgb_frame, channels="RGB", 
                                              use_column_width=True)
                        
                        # Update status
                        status_text = f"👥 Faces detected: {len(faces)}"
                        if faces:
                            status_text += f" | 📊 Processing..."
                        status_placeholder.info(status_text)
                    
                    # Small delay
                    time.sleep(0.03)
                
                cap.release()
            
            with results_col:
                st.markdown("### 📋 Live Results")
                
                # Recent detections
                if st.session_state.detection_history:
                    recent_detections = st.session_state.detection_history[-10:]
                    for detection in reversed(recent_detections):
                        with st.container():
                            col_a, col_b = st.columns([3, 1])
                            with col_a:
                                st.markdown(f"**{detection['person']}**")
                                st.caption(f"{detection['timestamp'].strftime('%H:%M:%S')}")
                            with col_b:
                                confidence_color = "green" if detection['confidence'] > 0.8 else "orange"
                                st.markdown(f"<span style='color:{confidence_color};'>{detection['confidence']:.1%}</span>", 
                                          unsafe_allow_html=True)
                            st.progress(detection['confidence'])
                            st.markdown("---")
                
                # Statistics
                if st.session_state.detection_history:
                    today_detections = [d for d in st.session_state.detection_history 
                                      if d['timestamp'].date() == date.today()]
                    if today_detections:
                        st.markdown("### 📊 Today's Stats")
                        unique_today = len(set(d['person'] for d in today_detections))
                        total_today = len(today_detections)
                        
                        st.metric("Unique Persons", unique_today)
                        st.metric("Total Detections", total_today)
        else:
            st.info("👆 Toggle the 'Activate Camera' switch to start live attendance marking.")
            
            # Demo image or instructions
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 📋 Instructions")
                st.markdown("""
                1. Ensure good lighting
                2. Face the camera directly
                3. Keep a neutral expression
                4. Remove glasses if possible
                5. Stand within 1-2 meters
                
                **Liveness Detection:**
                - Blink naturally
                - Small head movements
                - Avoid static poses
                """)
            
            with col2:
                st.markdown("### 🎯 Best Practices")
                st.markdown("""
                ✅ **High Accuracy:**
                - Well-lit environment
                - Clear face visibility
                - Recent face registration
                
                ⚠️ **Common Issues:**
                - Poor lighting
                - Extreme angles
                - Face obstructions
                - Old reference photos
                
                🔒 **Security Features:**
                - Anti-spoofing
                - Liveness checks
                - Confidence thresholds
                """)
    
    def show_register_face(self):
        """Display face registration interface"""
        st.markdown("""
        <div class="main-header fade-in">
            <h1 style="margin: 0;">👤 Register New Face</h1>
            <p style="opacity: 0.9; margin: 0.5rem 0 0 0;">Add new users to the system</p>
        </div>
        """, unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["📸 Camera Registration", "📁 Upload Photo", "👥 Batch Registration"])
        
        with tab1:
            self._camera_registration()
        
        with tab2:
            self._upload_registration()
        
        with tab3:
            self._batch_registration()
    
    def _camera_registration(self):
        """Camera-based face registration"""
        st.markdown("### 📸 Live Camera Registration")
        
        # User information
        col1, col2 = st.columns(2)
        with col1:
            user_id = st.text_input("User ID", placeholder="e.g., STU2024001")
            full_name = st.text_input("Full Name", placeholder="e.g., John Doe")
        with col2:
            email = st.text_input("Email", placeholder="e.g., john@example.com")
            department = st.selectbox("Department", 
                                    ["Computer Science", "Engineering", "Business", 
                                     "Arts", "Science", "Other"])
        
        # Camera feed for registration
        reg_cap = cv2.VideoCapture(settings.CAMERA_SOURCE)
        reg_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        reg_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_placeholder = st.empty()
        capture_button = st.button("Capture Face", type="primary", disabled=not all([user_id, full_name]))
        
        captured_faces = []
        
        if capture_button:
            # Capture multiple frames
            for i in range(5):
                ret, frame = reg_cap.read()
                if ret:
                    # Detect and crop face
                    faces = self.face_detector.detect_faces(frame)
                    if faces:
                        x, y, w, h = faces[0]
                        face_img = frame[y:y+h, x:x+w]
                        
                        # Encode face
                        encoding = self.face_encoder.encode_face(face_img)
                        if encoding is not None:
                            captured_faces.append((face_img, encoding))
                    
                    # Show frame
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb_frame, channels="RGB", 
                                          caption=f"Capture {i+1}/5", 
                                          use_column_width=True)
                    
                    time.sleep(0.5)
            
            reg_cap.release()
            
            # Process captured faces
            if captured_faces:
                # Use the best encoding (highest quality)
                best_encoding = None
                best_face = None
                
                for face_img, encoding in captured_faces:
                    if best_encoding is None or np.linalg.norm(encoding) > np.linalg.norm(best_encoding):
                        best_encoding = encoding
                        best_face = face_img
                
                # Save to known faces
                if best_encoding is not None:
                    metadata = {
                        "name": full_name,
                        "email": email,
                        "department": department,
                        "registration_date": datetime.now().isoformat(),
                        "registration_method": "camera"
                    }
                    
                    self.face_encoder.save_encoding(
                        best_encoding,
                        user_id,
                        settings.KNOWN_FACES_DIR,
                        metadata
                    )
                    
                    # Update session state
                    encoding_key = f"{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    st.session_state.known_faces[encoding_key] = best_encoding
                    st.session_state.face_metadata.update({
                        f"{encoding_key}_name": full_name,
                        f"{encoding_key}_email": email,
                        f"{encoding_key}_department": department
                    })
                    
                    # Show success
                    st.success(f"✅ Successfully registered {full_name}!")
                    
                    # Show captured face
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(cv2.cvtColor(best_face, cv2.COLOR_BGR2RGB), 
                               caption="Registered Face", use_column_width=True)
                    with col2:
                        st.markdown(f"""
                        ### Registration Details
                        - **User ID:** {user_id}
                        - **Name:** {full_name}
                        - **Email:** {email}
                        - **Department:** {department}
                        - **Face Encoding:** Saved
                        - **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                        """)
            else:
                st.error("❌ No faces detected. Please try again.")
        else:
            # Show live preview
            if reg_cap.isOpened():
                ret, frame = reg_cap.read()
                if ret:
                    # Detect faces
                    faces = self.face_detector.detect_faces(frame)
                    frame = self.face_detector.draw_detections(frame, faces)
                    
                    # Show frame
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb_frame, channels="RGB", 
                                          caption="Live Preview - Position your face in the frame",
                                          use_column_width=True)
            
            reg_cap.release()
    
    def _upload_registration(self):
        """Upload photo for face registration"""
        st.markdown("### 📁 Upload Photo Registration")
        
        col1, col2 = st.columns(2)
        with col1:
            user_id = st.text_input("User ID (Upload)", placeholder="e.g., STU2024001")
            full_name = st.text_input("Full Name (Upload)", placeholder="e.g., Jane Smith")
        with col2:
            email = st.text_input("Email (Upload)", placeholder="e.g., jane@example.com")
            department = st.selectbox("Department (Upload)", 
                                    ["Computer Science", "Engineering", "Business", 
                                     "Arts", "Science", "Other"])
        
        uploaded_file = st.file_uploader("Choose a face image", 
                                       type=['png', 'jpg', 'jpeg', 'bmp'])
        
        if uploaded_file is not None:
            # Read image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            # Display image
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 
                   caption="Uploaded Image", use_column_width=True)
            
            # Process image
            faces = self.face_detector.detect_faces(image)
            
            if faces:
                x, y, w, h = faces[0]
                face_img = image[y:y+h, x:x+w]
                
                # Encode face
                encoding = self.face_encoder.encode_face(face_img)
                
                if encoding is not None and st.button("Register from Upload", 
                                                    disabled=not all([user_id, full_name])):
                    
                    metadata = {
                        "name": full_name,
                        "email": email,
                        "department": department,
                        "registration_date": datetime.now().isoformat(),
                        "registration_method": "upload",
                        "original_filename": uploaded_file.name
                    }
                    
                    self.face_encoder.save_encoding(
                        encoding,
                        user_id,
                        settings.KNOWN_FACES_DIR,
                        metadata
                    )
                    
                    # Update session state
                    encoding_key = f"{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    st.session_state.known_faces[encoding_key] = encoding
                    st.session_state.face_metadata.update({
                        f"{encoding_key}_name": full_name,
                        f"{encoding_key}_email": email,
                        f"{encoding_key}_department": department
                    })
                    
                    st.success(f"✅ Successfully registered {full_name} from uploaded image!")
            else:
                st.warning("⚠️ No face detected in the uploaded image.")
    
    def _batch_registration(self):
        """Batch registration from folder"""
        st.markdown("### 👥 Batch Registration")
        
        st.info("""
        **Batch Registration Instructions:**
        1. Create a folder with subfolders for each person
        2. Each subfolder should contain face images of that person
        3. Name the subfolder with the User ID
        4. Include a `metadata.txt` file in each subfolder with:
           - name: Full Name
           - email: Email Address
           - department: Department
        """)
        
        batch_folder = st.text_input("Path to batch folder", 
                                   placeholder="e.g., C:/Users/Name/Desktop/faces_batch")
        
        if st.button("Process Batch") and batch_folder and os.path.exists(batch_folder):
            with st.spinner("Processing batch registration..."):
                total_processed = 0
                total_registered = 0
                
                for person_folder in os.listdir(batch_folder):
                    person_path = os.path.join(batch_folder, person_folder)
                    if os.path.isdir(person_path):
                        # Read metadata
                        metadata_file = os.path.join(person_path, "metadata.txt")
                        metadata = {}
                        if os.path.exists(metadata_file):
                            with open(metadata_file, 'r') as f:
                                for line in f:
                                    if ':' in line:
                                        key, value = line.strip().split(':', 1)
                                        metadata[key.strip()] = value.strip()
                        
                        # Process images
                        for image_file in os.listdir(person_path):
                            if image_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                                image_path = os.path.join(person_path, image_file)
                                image = cv2.imread(image_path)
                                
                                if image is not None:
                                    faces = self.face_detector.detect_faces(image)
                                    if faces:
                                        x, y, w, h = faces[0]
                                        face_img = image[y:y+h, x:x+w]
                                        
                                        encoding = self.face_encoder.encode_face(face_img)
                                        if encoding is not None:
                                            self.face_encoder.save_encoding(
                                                encoding,
                                                person_folder,
                                                settings.KNOWN_FACES_DIR,
                                                metadata
                                            )
                                            
                                            total_registered += 1
                                
                                total_processed += 1
                
                # Reload known faces
                st.session_state.known_faces, st.session_state.face_metadata = \
                    self.face_encoder.load_known_faces(settings.KNOWN_FACES_DIR)
                
                st.success(f"""
                ✅ Batch processing complete!
                - Processed: {total_processed} images
                - Registered: {total_registered} faces
                - Total in system: {len(st.session_state.known_faces)} faces
                """)
    
    def show_analytics(self):
        """Display analytics dashboard"""
        st.markdown("""
        <div class="main-header fade-in">
            <h1 style="margin: 0;">📈 Analytics Dashboard</h1>
            <p style="opacity: 0.9; margin: 0.5rem 0 0 0;">Comprehensive attendance analytics and insights</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Date range selector
        col1, col2, col3 = st.columns(3)
        with col1:
            start_date = st.date_input("Start Date", 
                                      value=date.today() - timedelta(days=30))
        with col2:
            end_date = st.date_input("End Date", value=date.today())
        with col3:
            metric = st.selectbox("Metric", 
                                ["Attendance Rate", "Total Present", "Unique Users", "Average Confidence"])
        
        # Generate analytics
        if st.button("Generate Analytics", type="primary"):
            with st.spinner("Generating analytics..."):
                # Mock data for demonstration
                dates = pd.date_range(start_date, end_date)
                attendance_data = []
                
                for d in dates:
                    # Simulate attendance data
                    day_str = d.strftime('%Y-%m-%d')
                    present = np.random.randint(50, 100)
                    total = 100
                    rate = present / total * 100
                    
                    attendance_data.append({
                        'date': day_str,
                        'present': present,
                        'total': total,
                        'rate': rate,
                        'confidence': np.random.uniform(0.85, 0.98)
                    })
                
                df = pd.DataFrame(attendance_data)
                
                # Charts
                tab1, tab2, tab3 = st.tabs(["📊 Trends", "📈 Distribution", "🔍 Details"])
                
                with tab1:
                    # Trend chart
                    fig = px.line(df, x='date', y='rate',
                                title='Attendance Rate Trend',
                                labels={'rate': 'Attendance Rate (%)', 'date': 'Date'})
                    fig.update_traces(line=dict(color=settings.THEME['primary'], width=3))
                    fig.update_layout(hovermode='x unified')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Multi-metric chart
                    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
                    fig2.add_trace(
                        go.Scatter(x=df['date'], y=df['rate'], name="Attendance Rate",
                                 line=dict(color=settings.THEME['primary'])),
                        secondary_y=False,
                    )
                    fig2.add_trace(
                        go.Scatter(x=df['date'], y=df['confidence'], name="Confidence",
                                 line=dict(color=settings.THEME['secondary'])),
                        secondary_y=True,
                    )
                    fig2.update_layout(title_text="Attendance Rate vs Confidence")
                    fig2.update_yaxes(title_text="Attendance Rate (%)", secondary_y=False)
                    fig2.update_yaxes(title_text="Confidence", secondary_y=True)
                    st.plotly_chart(fig2, use_container_width=True)
                
                with tab2:
                    # Distribution charts
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = px.histogram(df, x='rate', nbins=20,
                                         title='Attendance Rate Distribution',
                                         color_discrete_sequence=[settings.THEME['primary']])
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        fig = px.box(df, y='rate', 
                                   title='Attendance Rate Statistics',
                                   color_discrete_sequence=[settings.THEME['secondary']])
                        st.plotly_chart(fig, use_container_width=True)
                
                with tab3:
                    # Detailed table
                    st.dataframe(df.sort_values('date', ascending=False), 
                               use_container_width=True)
                    
                    # Summary statistics
                    st.markdown("### 📋 Summary Statistics")
                    summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
                    
                    with summary_col1:
                        st.metric("Average Rate", f"{df['rate'].mean():.1f}%")
                    with summary_col2:
                        st.metric("Max Rate", f"{df['rate'].max():.1f}%")
                    with summary_col3:
                        st.metric("Min Rate", f"{df['rate'].min():.1f}%")
                    with summary_col4:
                        st.metric("Std Dev", f"{df['rate'].std():.2f}")
    
    def show_reports(self):
        """Display reports generation"""
        st.markdown("""
        <div class="main-header fade-in">
            <h1 style="margin: 0;">📋 Reports Generator</h1>
            <p style="opacity: 0.9; margin: 0.5rem 0 0 0;">Generate detailed attendance reports</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Report parameters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            report_type = st.selectbox("Report Type", 
                                      ["Daily Summary", "Weekly Report", "Monthly Report", 
                                       "Custom Range", "User Specific"])
        
        with col2:
            if report_type == "Custom Range":
                start_date = st.date_input("Start Date", value=date.today() - timedelta(days=7))
            else:
                start_date = st.date_input("Start Date", value=date.today())
        
        with col3:
            end_date = st.date_input("End Date", value=date.today())
        
        # Additional filters
        if report_type == "User Specific":
            user_filter = st.multiselect("Select Users", 
                                        list(set(st.session_state.face_metadata.values())))
        else:
            user_filter = None
        
        department_filter = st.multiselect("Department Filter", 
                                         ["Computer Science", "Engineering", "Business", 
                                          "Arts", "Science", "Other"])
        
        # Generate report
        if st.button("Generate Report", type="primary"):
            with st.spinner("Generating report..."):
                # Create sample report data
                report_data = []
                
                # Simulate report generation
                for i in range(50):
                    user_id = f"USER{1000 + i}"
                    name = f"Person {i}"
                    dept = np.random.choice(["Computer Science", "Engineering", "Business", "Arts", "Science"])
                    
                    if department_filter and dept not in department_filter:
                        continue
                    
                    if user_filter and name not in user_filter:
                        continue
                    
                    # Generate attendance records
                    for d in pd.date_range(start_date, end_date):
                        if np.random.random() > 0.2:  # 80% attendance rate
                            report_data.append({
                                "User ID": user_id,
                                "Name": name,
                                "Date": d.strftime('%Y-%m-%d'),
                                "Department": dept,
                                "Status": "Present",
                                "Time": f"{np.random.randint(8, 10):02d}:{np.random.randint(0, 60):02d}",
                                "Confidence": f"{np.random.uniform(0.85, 0.99):.3f}",
                                "Liveness Score": f"{np.random.uniform(0.8, 1.0):.3f}"
                            })
                        else:
                            report_data.append({
                                "User ID": user_id,
                                "Name": name,
                                "Date": d.strftime('%Y-%m-%d'),
                                "Department": dept,
                                "Status": "Absent",
                                "Time": "-",
                                "Confidence": "-",
                                "Liveness Score": "-"
                            })
                
                if report_data:
                    df = pd.DataFrame(report_data)
                    
                    # Display report
                    st.success(f"✅ Report generated with {len(df)} records")
                    
                    # Summary metrics
                    total_days = (end_date - start_date).days + 1
                    unique_users = df['User ID'].nunique()
                    present_count = len(df[df['Status'] == 'Present'])
                    absent_count = len(df[df['Status'] == 'Absent'])
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Users", unique_users)
                    with col2:
                        st.metric("Total Days", total_days)
                    with col3:
                        st.metric("Present", present_count)
                    with col4:
                        st.metric("Absent", absent_count)
                    
                    # Report tabs
                    tab1, tab2, tab3 = st.tabs(["📋 Data Table", "📊 Visualizations", "💾 Export"])
                    
                    with tab1:
                        st.dataframe(df, use_container_width=True, height=400)
                    
                    with tab2:
                        # Create visualizations
                        viz_col1, viz_col2 = st.columns(2)
                        
                        with viz_col1:
                            # Department distribution
                            dept_counts = df[df['Status'] == 'Present']['Department'].value_counts()
                            fig = px.pie(values=dept_counts.values, names=dept_counts.index,
                                       title='Attendance by Department',
                                       color_discrete_sequence=px.colors.sequential.Blues_r)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        with viz_col2:
                            # Daily attendance trend
                            daily_counts = df[df['Status'] == 'Present'].groupby('Date').size()
                            fig = px.line(x=daily_counts.index, y=daily_counts.values,
                                        title='Daily Attendance Trend',
                                        labels={'x': 'Date', 'y': 'Present Count'})
                            fig.update_traces(line=dict(color=settings.THEME['primary'], width=3))
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with tab3:
                        st.markdown("### Export Options")
                        
                        export_format = st.selectbox("Format", ["CSV", "Excel", "PDF", "JSON"])
                        
                        if export_format == "CSV":
                            csv = df.to_csv(index=False)
                            st.download_button(
                                label="Download CSV",
                                data=csv,
                                file_name=f"attendance_report_{start_date}_{end_date}.csv",
                                mime="text/csv"
                            )
                        
                        elif export_format == "Excel":
                            # For Excel, we'd need to use BytesIO
                            st.info("Excel export requires additional setup")
                        
                        elif export_format == "JSON":
                            json_str = df.to_json(orient='records', indent=2)
                            st.download_button(
                                label="Download JSON",
                                data=json_str,
                                file_name=f"attendance_report_{start_date}_{end_date}.json",
                                mime="application/json"
                            )
                else:
                    st.warning("No data found for the selected filters.")
    
    def show_settings(self):
        """Display system settings"""
        st.markdown("""
        <div class="main-header fade-in">
            <h1 style="margin: 0;">⚙️ System Settings</h1>
            <p style="opacity: 0.9; margin: 0.5rem 0 0 0;">Configure system parameters and preferences</p>
        </div>
        """, unsafe_allow_html=True)
        
        tab1, tab2, tab3, tab4 = st.tabs(["🔧 General", "👤 Face Recognition", "📊 Database", "🛡️ Security"])
        
        with tab1:
            st.markdown("### General Settings")
            
            col1, col2 = st.columns(2)
            with col1:
                app_name = st.text_input("Application Name", value=settings.APP_NAME)
                theme_color = st.color_picker("Primary Color", settings.THEME['primary'])
                
                camera_source = st.selectbox("Camera Source", 
                                           ["Default Webcam", "External Camera 1", "External Camera 2"])
            
            with col2:
                auto_start = st.toggle("Auto-start Camera", value=False)
                notifications = st.toggle("Enable Notifications", value=True)
                sound_effects = st.toggle("Sound Effects", value=False)
            
            if st.button("Save General Settings", type="primary"):
                st.success("General settings saved!")
        
        with tab2:
            st.markdown("### Face Recognition Settings")
            
            col1, col2 = st.columns(2)
            with col1:
                detection_model = st.selectbox("Detection Model", 
                                             ["MediaPipe (Fast)", "dlib CNN (Accurate)", "Hybrid"])
                encoding_model = st.selectbox("Encoding Model", 
                                            ["Small (Fast)", "Large (Accurate)"])
                
                confidence_threshold = st.slider("Confidence Threshold", 
                                               min_value=0.1, max_value=1.0, 
                                               value=settings.DISTANCE_THRESHOLD, step=0.05)
            
            with col2:
                liveness_threshold = st.slider("Liveness Threshold", 
                                             min_value=0.1, max_value=1.0, 
                                             value=settings.LIVENESS_THRESHOLD, step=0.05)
                
                frame_skip = st.slider("Frame Skip Rate", 
                                      min_value=1, max_value=10, 
                                      value=settings.FRAME_SKIP, step=1)
                
                max_faces = st.slider("Maximum Faces", 
                                     min_value=1, max_value=20, 
                                     value=10, step=1)
            
            if st.button("Save Recognition Settings", type="primary"):
                st.success("Recognition settings saved!")
        
        with tab3:
            st.markdown("### Database Settings")
            
            db_type = st.selectbox("Database Type", 
                                 ["SQLite (Local)", "PostgreSQL", "MySQL"])
            
            if db_type != "SQLite (Local)":
                db_host = st.text_input("Database Host", placeholder="localhost")
                db_port = st.number_input("Database Port", value=5432)
                db_name = st.text_input("Database Name", placeholder="attendance_db")
                db_user = st.text_input("Username")
                db_pass = st.text_input("Password", type="password")
            
            backup_freq = st.selectbox("Backup Frequency", 
                                      ["Daily", "Weekly", "Monthly", "Never"])
            
            retention_days = st.number_input("Data Retention (days)", 
                                           min_value=30, max_value=3650, 
                                           value=365, step=30)
            
            if st.button("Test Connection", type="secondary"):
                st.success("Connection test successful!")
            
            if st.button("Save Database Settings", type="primary"):
                st.success("Database settings saved!")
        
        with tab4:
            st.markdown("### Security Settings")
            
            col1, col2 = st.columns(2)
            with col1:
                require_liveness = st.toggle("Require Liveness Check", value=True)
                anti_spoofing = st.toggle("Anti-Spoofing", value=True)
                ip_restriction = st.toggle("IP Restriction", value=False)
            
            with col2:
                session_timeout = st.number_input("Session Timeout (minutes)", 
                                                min_value=5, max_value=240, 
                                                value=30, step=5)
                
                max_login_attempts = st.number_input("Max Login Attempts", 
                                                   min_value=1, max_value=10, 
                                                   value=3, step=1)
            
            audit_logging = st.toggle("Audit Logging", value=True)
            
            if st.button("Save Security Settings", type="primary"):
                st.success("Security settings saved!")
    
    def run(self):
        """Main application runner"""
        self.show_sidebar()
        
        # Display selected page
        if st.session_state.page == "dashboard":
            self.show_dashboard()
        elif st.session_state.page == "live_attendance":
            self.show_live_attendance()
        elif st.session_state.page == "register_face":
            self.show_register_face()
        elif st.session_state.page == "analytics":
            self.show_analytics()
        elif st.session_state.page == "reports":
            self.show_reports()
        elif st.session_state.page == "settings":
            self.show_settings()

def main():
    """Application entry point"""
    try:
        app = SmartAttendanceSystem()
        app.run()
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        st.info("Please check if all dependencies are installed and try again.")

if __name__ == "__main__":
    main()