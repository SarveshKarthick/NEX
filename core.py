import cv2
import os
from deepface import DeepFace
import pyttsx3
import time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import threading

@dataclass
class PersonInfo:
    """Store information about a recognized person"""
    filepath: str
    greeting: str
    description: str

@dataclass
class DetectedFace:
    """Store information about a detected face"""
    name: str
    bbox: Tuple[int, int, int, int]
    known: bool
    confidence: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary format for UI compatibility"""
        return {
            'name': self.name,
            'bbox': self.bbox,
            'known': self.known,
            'confidence': self.confidence
        }

class FaceRecognitionCore:
    def __init__(self,
                 known_faces_dir: str = "known_faces",
                 min_confidence: float = 0.6,
                 recognition_cooldown: float = 3.0,
                 model_name: str = 'VGG-Face'):
        """
        Initialize the face recognition system with configurable parameters.

        Args:
            known_faces_dir (str): Directory path for storing known face images
            min_confidence (float): Minimum confidence threshold for face recognition
            recognition_cooldown (float): Time in seconds between repeated recognitions
            model_name (str): Name of the DeepFace model to use
        """
        # Configure logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Core settings
        self.known_faces_dir = Path(known_faces_dir)
        self.min_confidence = min_confidence
        self.recognition_cooldown = recognition_cooldown
        self.model_name = model_name

        # State management
        self.people: Dict[str, PersonInfo] = {}
        self.last_recognition_time: Dict[str, float] = {}
        self.is_recognition_active = False
        self.is_speaking = False
        self.speech_lock = threading.Lock()

        # Backwards compatibility - mirror of self.people for UI compatibility
        self._known_faces: Dict[str, str] = {}

        # Initialize components
        self._initialize_components()

        # Load existing faces
        self.load_faces_from_directory()

    @property
    def known_faces(self) -> Dict[str, str]:
        """Backwards compatibility property for UI access"""
        return self._known_faces

    def _initialize_components(self):
        """Initialize core system components"""
        try:
            # Create storage directory
            self.known_faces_dir.mkdir(parents=True, exist_ok=True)

            # Initialize TTS engine in a separate thread
            self.tts_executor = ThreadPoolExecutor(max_workers=1)
            self.engine = pyttsx3.init()

            # Add speech completion callback
            self.engine.connect('finished-utterance', self._on_speech_finished)

            # Load face detector
            cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
            self.face_detector = cv2.CascadeClassifier(str(cascade_path))

            # Initialize DeepFace
            self.face_recognizer = DeepFace

        except Exception as e:
            self.logger.error(f"Failed to initialize components: {str(e)}")
            raise

    def _on_speech_finished(self, name, completed):
        """Callback for when speech output is complete"""
        with self.speech_lock:
            self.is_speaking = False
            self.logger.debug("Speech completed, recognition resumed")

    def get_greeting(self, name: str) -> str:
        """
        Get the greeting message for a person.

        Args:
            name (str): Name of the person

        Returns:
            str: Greeting message
        """
        person = self.people.get(name)
        if person:
            return person.greeting
        return "Hello!"

    def get_description(self, name: str) -> str:
        """
        Get the description for a person.

        Args:
            name (str): Name of the person

        Returns:
            str: Description
        """
        person = self.people.get(name)
        if person:
            return person.description
        return "No description available."

    def update_greeting(self, name: str, greeting: str):
        """
        Update the greeting message for a person.

        Args:
            name (str): Name of the person
            greeting (str): New greeting message
        """
        if name in self.people:
            self.people[name].greeting = greeting

    def update_description(self, name: str, description: str):
        """
        Update the description for a person.

        Args:
            name (str): Name of the person
            description (str): New description
        """
        if name in self.people:
            self.people[name].description = description

    def load_faces_from_directory(self) -> int:
        """
        Load known faces from directory.

        Returns:
            int: Number of faces loaded
        """
        try:
            self.people.clear()
            self._known_faces.clear()
            loaded = 0

            for image_path in self.known_faces_dir.glob("*.[jp][pn][g]"):
                name = image_path.stem.split('_')[0]
                filepath = str(image_path)

                self.people[name] = PersonInfo(
                    filepath=filepath,
                    greeting=f"Hello {name}!",
                    description=f"Description for {name}"
                )
                self._known_faces[name] = filepath
                loaded += 1

            self.logger.info(f"Loaded {loaded} faces from directory")
            return loaded

        except Exception as e:
            self.logger.error(f"Failed to load faces: {str(e)}")
            return 0

    def capture_and_save_face(self, frame: np.ndarray, name: str) -> Optional[str]:
        """
        Capture and save a face image with validation.

        Args:
            frame (np.ndarray): Input frame containing the face
            name (str): Name of the person

        Returns:
            Optional[str]: Path to saved image if successful, None otherwise
        """
        try:
            # Validate frame contains a face
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

            if len(faces) != 1:
                self.logger.warning(f"Expected 1 face, found {len(faces)}")
                return None

            filename = self.known_faces_dir / f"{name}_0.jpg"
            cv2.imwrite(str(filename), frame)

            filepath = str(filename)
            self.people[name] = PersonInfo(
                filepath=filepath,
                greeting=f"Hello {name}!",
                description=f"Description for {name}"
            )
            self._known_faces[name] = filepath

            return filepath

        except Exception as e:
            self.logger.error(f"Failed to capture face: {str(e)}")
            return None

    def process_frame(self, frame: np.ndarray) -> List[dict]:
        """
        Process a video frame for face detection and recognition.

        Args:
            frame (np.ndarray): Input video frame

        Returns:
            List[dict]: List of detected faces with their information
        """
        if not self.is_recognition_active:
            return []

        # Skip processing if currently speaking
        with self.speech_lock:
            if self.is_speaking:
                return []

        current_time = time.time()
        detected_faces = []

        try:
            # Detect faces using OpenCV
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_regions = self.face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )

            # Skip recognition if no faces detected
            if len(face_regions) == 0:
                return []

            # Process each detected face
            for (x, y, w, h) in face_regions:
                # Extract face region
                face_img = frame[y:y+h, x:x+w]

                try:
                    # Perform recognition on the face region
                    results = self.face_recognizer.find(
                        img_path=face_img,
                        db_path=str(self.known_faces_dir),
                        model_name=self.model_name,
                        enforce_detection=False
                    )

                    if not results[0].empty:
                        # Process known face
                        match = results[0].iloc[0]
                        confidence = 1 - float(match['distance'])

                        if confidence >= self.min_confidence:
                            identity = Path(match['identity']).stem.split('_')[0]
                            person = self.people.get(identity)

                            if person and current_time - self.last_recognition_time.get(identity, 0) >= self.recognition_cooldown:
                                # Only announce if we're not already speaking
                                with self.speech_lock:
                                    if not self.is_speaking:
                                        self.is_speaking = True
                                        self.tts_executor.submit(
                                            self._announce,
                                            f"{person.greeting} {person.description}"
                                        )
                                        self.last_recognition_time[identity] = current_time

                            detected_faces.append({
                                'name': identity,
                                'bbox': (x, y, w, h),
                                'known': True,
                                'confidence': confidence
                            })
                        else:
                            # Low confidence match treated as unknown
                            detected_faces.append({
                                'name': 'Unknown',
                                'bbox': (x, y, w, h),
                                'known': False,
                                'confidence': confidence
                            })
                    else:
                        # Unknown face
                        detected_faces.append({
                            'name': 'Unknown',
                            'bbox': (x, y, w, h),
                            'known': False,
                            'confidence': 0.0
                        })

                        # Announce unknown face with cooldown
                        if current_time - self.last_recognition_time.get('unknown', 0) >= self.recognition_cooldown:
                            self.last_recognition_time['unknown'] = current_time

                except Exception as e:
                    self.logger.error(f"Error processing individual face: {str(e)}")
                    continue

        except Exception as e:
            self.logger.error(f"Error processing frame: {str(e)}")

        return detected_faces

    def _announce(self, text: str):
        """
        Thread-safe text-to-speech announcement.

        Args:
            text (str): Text to be announced
        """
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            self.logger.error(f"TTS error: {str(e)}")
            # Ensure speaking state is reset in case of error
            with self.speech_lock:
                self.is_speaking = False

    def update_person_info(self, name: str, greeting: Optional[str] = None, description: Optional[str] = None):
        """
        Update a person's information.

        Args:
            name (str): Name of the person to update
            greeting (Optional[str]): New greeting message
            description (Optional[str]): New description
        """
        if name not in self.people:
            self.logger.warning(f"Person {name} not found")
            return

        person = self.people[name]
        if greeting is not None:
            person.greeting = greeting
        if description is not None:
            person.description = description

    def get_known_faces_count(self) -> int:
        """
        Get number of known faces.

        Returns:
            int: Number of known faces
        """
        return len(self.people)

    def get_person_info(self, name: str) -> Optional[PersonInfo]:
        """
        Get information about a person.

        Args:
            name (str): Name of the person

        Returns:
            Optional[PersonInfo]: Person's information if found, None otherwise
        """
        return self.people.get(name)

    def toggle_recognition(self, active: bool):
        """
        Toggle face recognition on/off.

        Args:
            active (bool): Whether to activate face recognition
        """
        self.is_recognition_active = active
        self.logger.info(f"Face recognition {'activated' if active else 'deactivated'}")

    def cleanup(self):
        """Cleanup resources"""
        try:
            self.tts_executor.shutdown()
            self.engine.stop()
        except Exception as e:
            self.logger.error(f"Cleanup error: {str(e)}")