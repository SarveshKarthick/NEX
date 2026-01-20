import cv2
import tkinter as tk
import customtkinter as ctk
from tkinter import messagebox, filedialog
import threading
from core import FaceRecognitionCore
from PIL import Image, ImageTk
import os
import urllib.request

# Set the appearance mode and color theme
ctk.set_appearance_mode("light")  # Light mode
ctk.set_default_color_theme("blue")  # Blue theme

class FaceRecognitionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Initialize core functionality
        self.core = FaceRecognitionCore()

        # Configure window
        self.title("Ready to get recognized!")
        self.geometry("1000x700")
        self.minsize(800, 600)
        self.configure(fg_color="#FFFFFF")  # White background

        # Initialize camera variables
        self.cap = None
        self.current_frame = None

        # Initialize GIF variables
        self.gif_label = None
        self.gif_frames = []
        self.current_frame_index = 1

        # Center container
        self.container = ctk.CTkFrame(self, corner_radius=0, width=800, height=700)
        self.container.pack_propagate(False)
        self.container.place(relx=0.5, rely=0.5, anchor="center")

        # Download and load GIF
        self.setup_robot_gif()

        # Create all frames
        self.create_frames()

        # Show main menu initially
        self.show_main_menu()

        # Bind window close event
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def setup_robot_gif(self):
        """Download and setup the robot GIF"""
        gif_filename = "robo.gif"

        # Check if GIF already exists locally
        if not os.path.exists(gif_filename):
            try:
                # Download the GIF
                urllib.request.urlretrieve(gif_filename)
            except Exception as e:
                print(f"Failed to download GIF: {e}")
                return

        # Create and position the GIF label
        self.gif_label = ctk.CTkLabel(self.container)
        self.gif_label.place(relx=0.5, rely=0.2, anchor="center")  # Position at top center

        # Load the GIF frames
        try:
            gif = Image.open(gif_filename)
            self.gif_frames = []

            try:
                while True:
                    frame = gif.copy()
                    # Resize frame to fit nicely in the container
                    frame = frame.resize((200, 150), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(frame)
                    self.gif_frames.append(photo)
                    gif.seek(len(self.gif_frames))
            except EOFError:
                pass  # End of frames

            # Start animation if frames were loaded
            if self.gif_frames:
                self.animate_gif()
        except Exception as e:
            print(f"Error loading GIF: {e}")

    def animate_gif(self):
        """Animate the robot GIF"""
        if self.gif_frames and self.gif_label:
            # Update current frame
            self.gif_label.configure(image=self.gif_frames[self.current_frame_index])

            # Move to next frame
            self.current_frame_index = (self.current_frame_index + 1) % len(self.gif_frames)

            # Schedule next frame (adjust timing as needed)
            self.after(100, self.animate_gif)

    def on_closing(self):
        self.core.is_recognition_active = False
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        self.quit()

    def create_frames(self):
        # Create all frames but don't show them yet
        self.main_menu_frame = self.create_main_menu()
        self.register_face_frame = self.create_register_face_frame()
        self.customize_greetings_frame = self.create_customize_greetings_frame()

    def show_frame(self, frame):
        # Hide current frame if exists
        if self.current_frame:
            self.current_frame.pack_forget()

        # Show new frame
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        self.current_frame = frame

        # Handle camera for register face frame
        if frame == self.register_face_frame:
            self.start_camera_feed()
        else:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def show_main_menu(self):
        self.show_frame(self.main_menu_frame)
        self.update_faces_counter()

    def create_main_menu(self):
        frame = ctk.CTkFrame(self.container, fg_color="transparent")

        # App Title
        title_label = ctk.CTkLabel(
            frame,
            text="Ready to get Recognized!",
            font=("Helvetica", 36, "bold"),
            text_color="#2C3E50"
        )
        title_label.pack(pady=(10, 30))

        # Button style
        button_style = {
            "width": 300,
            "height": 60,
            "font": ("Helvetica", 18),
            "corner_radius": 0,  # Rectangular buttons
            "hover_color": "#4A90E2",
            "fg_color": "#3498DB",
            "text_color": "white"
        }

        # Main menu buttons
        load_button = ctk.CTkButton(
            frame,
            text="📂 Face Acquisition",
            command=self.load_known_faces,
            **button_style
        )
        load_button.pack(pady=20)

        register_button = ctk.CTkButton(
            frame,
            text="👤 Enroll Face",
            command=lambda: self.show_frame(self.register_face_frame),
            **button_style
        )
        register_button.pack(pady=20)

        greet_button = ctk.CTkButton(
            frame,
            text="💬 Personalize Greetings",
            command=self.show_customize_greetings,
            **button_style
        )
        greet_button.pack(pady=20)

        # Recognition Status
        self.status_label = ctk.CTkLabel(
            frame,
            text="Ready to Recognize Faces?",
            font=("Helvetica", 18, "italic"),
            text_color="black"
        )
        self.status_label.pack(pady=20)

        # Start Recognition Button (keeping original colors)
        self.recognize_button = ctk.CTkButton(
            frame,
            text="🔍 Start",
            command=self.start_recognition,
            width=350,
            height=70,
            font=("Helvetica", 20, "bold"),
            fg_color="#27AE60",
            hover_color="#2ECC71",
            corner_radius=0  # Rectangular button
        )
        self.recognize_button.pack(pady=30)

        # Faces Counter
        self.faces_counter = ctk.CTkLabel(
            frame,
            text="Known Faces: 0",
            font=("Helvetica", 16),
            text_color="#95A5A6"
        )
        self.faces_counter.pack(pady=10)

        return frame

    def create_register_face_frame(self):
        frame = ctk.CTkFrame(self.container, fg_color="transparent")

        # Title
        title_label = ctk.CTkLabel(
            frame,
            text="Register New Face",
            font=("Helvetica", 28, "bold"),
            text_color="#2C3E50"
        )
        title_label.pack(pady=(10, 20))

        # Instructions
        instruction_label = ctk.CTkLabel(
            frame,
            text="Position your face and press 'Capture'.\nTry different angles and expressions.",
            font=("Helvetica", 16),
            text_color="#7F8C8D"
        )
        instruction_label.pack(pady=20)

        # Camera feed label
        self.camera_label = tk.Label(frame)
        self.camera_label.pack(expand=True, fill="both", padx=20, pady=20)

        # Name entry
        self.name_entry = ctk.CTkEntry(
            frame,
            placeholder_text="Enter your name",
            width=300,
            font=("Helvetica", 16)
        )
        self.name_entry.pack(pady=20)

        # Buttons frame
        buttons_frame = ctk.CTkFrame(frame, fg_color="transparent")
        buttons_frame.pack(side="bottom", fill="x", pady=20, padx=20)

        # Capture button
        self.capture_button = ctk.CTkButton(
            buttons_frame,
            text="📸 Capture",
            command=self.capture_face,
            width=150,
            height=50,
            font=("Helvetica", 16),
            fg_color="#3498DB",
            hover_color="#4A90E2",
            corner_radius=0
        )
        self.capture_button.pack(side="left", padx=10)

        # Back button
        back_button = ctk.CTkButton(
            buttons_frame,
            text="↩ Back",
            command=self.show_main_menu,
            width=150,
            height=50,
            font=("Helvetica", 16),
            fg_color="#E74C3C",
            hover_color="#C0392B",
            corner_radius=0
        )
        back_button.pack(side="right", padx=10)

        return frame

    def create_customize_greetings_frame(self):
        frame = ctk.CTkFrame(self.container, fg_color="transparent")

        # Title
        title_label = ctk.CTkLabel(
            frame,
            text="Customize Greetings",
            font=("Helvetica", 28, "bold"),
            text_color="#2C3E50"
        )
        title_label.pack(pady=(10, 20))

        # Scrollable frame for greetings
        self.scrollable_frame = ctk.CTkScrollableFrame(
            frame,
            width=800,  # Increased width to accommodate horizontal layout
            height=400,
            fg_color="#ECF0F1"
        )
        self.scrollable_frame.pack(padx=20, pady=20, fill="both", expand=True)

        # Save button
        save_button = ctk.CTkButton(
            frame,
            text="💾 Save",
            command=self.save_greetings_and_descriptions,
            width=150,
            height=50,
            font=("Helvetica", 14),
            fg_color="#3498DB",
            hover_color="#4A90E2",
            corner_radius=0
        )
        save_button.pack(pady=20)

        # Back button
        back_button = ctk.CTkButton(
            frame,
            text="↩ Back to Menu",
            command=self.show_main_menu,
            width=200,
            height=50,
            font=("Helvetica", 18),
            fg_color="#E74C3C",
            hover_color="#C0392B",
            corner_radius=0
        )
        back_button.pack(pady=10)

        return frame

    def update_faces_counter(self):
        self.faces_counter.configure(
            text=f"Known Faces: {self.core.get_known_faces_count()}"
        )

    def load_known_faces(self):
        directory = filedialog.askdirectory(
            title="Select Directory with Face Images",
            initialdir="known_faces"
        )

        if directory:
            loaded_count = self.core.load_faces_from_directory(directory)
            self.update_faces_counter()
            messagebox.showinfo("Success", f"{loaded_count} faces loaded successfully!")

    def start_camera_feed(self):
        self.cap = cv2.VideoCapture(0)
        self.update_camera_feed()

    def update_camera_feed(self):
        if self.cap is not None and self.current_frame == self.register_face_frame:
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame_rgb)
                frame = frame.resize((400, 300))
                photo = ImageTk.PhotoImage(image=frame)
                self.camera_label.configure(image=photo)
                self.camera_label.image = photo

            self.after(10, self.update_camera_feed)

    def capture_face(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Error", "Please enter a name first!")
            return

        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                self.core.capture_and_save_face(frame, name)
                messagebox.showinfo("Success", f"Face registered for {name}!")
                self.add_description(name)

    def add_description(self, name):
        dialog = ctk.CTkInputDialog(
            text=f"Enter a description for {name}:",
            title="Add Description"
        )
        description = dialog.get_input()
        if description:
            self.core.update_description(name, description)
            messagebox.showinfo("Success", "Description saved!")

        self.show_main_menu()

    def show_customize_greetings(self):
        # Clear existing widgets
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()

        # Create entry fields for each known face
        self.greeting_entries = {}
        self.description_entries = {}

        for name in self.core.known_faces.keys():
            # Main container for each person
            person_container = ctk.CTkFrame(self.scrollable_frame)
            person_container.pack(fill="x", pady=5, padx=5, expand=True)

            # Name row
            name_label = ctk.CTkLabel(
                person_container,
                text=name,
                font=("Helvetica", 12, "bold"),
                text_color="#2C3E50"
            )
            name_label.pack(fill="x", padx=5, pady=5)

            # Container for greeting and description
            entry_container = ctk.CTkFrame(person_container)
            entry_container.pack(fill="x", padx=5, pady=(0, 5), expand=True)

            # Configure grid columns to be equal width
            entry_container.grid_columnconfigure(0, weight=1)
            entry_container.grid_columnconfigure(1, weight=1)

            # Greeting section
            greeting_label = ctk.CTkLabel(
                entry_container,
                text="Greeting:",
                font=("Helvetica", 10),
                text_color="#7F8C8D"
            )
            greeting_label.grid(row=0, column=0, sticky="w", padx=5)

            greeting_entry = ctk.CTkTextbox(
                entry_container,
                font=("Helvetica", 10),
                height=50
            )
            greeting_entry.grid(row=1, column=0, sticky="ew", padx=5)
            greeting_entry.insert("1.0", self.core.get_greeting(name))
            self.greeting_entries[name] = greeting_entry

            # Description section
            description_label = ctk.CTkLabel(
                entry_container,
                text="Description:",
                font=("Helvetica", 10),
                text_color="#7F8C8D"
            )
            description_label.grid(row=0, column=1, sticky="w", padx=5)

            description_entry = ctk.CTkTextbox(
                entry_container,
                font=("Helvetica", 10),
                height=50
            )
            description_entry.grid(row=1, column=1, sticky="ew", padx=5)
            description_entry.insert("1.0", self.core.get_description(name))
            self.description_entries[name] = description_entry
            self.show_frame(self.customize_greetings_frame)

    def save_greetings_and_descriptions(self):
        for name, entry in self.greeting_entries.items():
            self.core.update_greeting(name, entry.get("1.0", "end-1c"))
        for name, entry in self.description_entries.items():
            self.core.update_description(name, entry.get("1.0", "end-1c"))

        messagebox.showinfo("Success", "Greetings and descriptions saved!")
        self.show_main_menu()

    def start_recognition(self):
        if not self.core.known_faces:
            messagebox.showerror("Error", "Please load known faces first!")
            return

        self.core.is_recognition_active = not self.core.is_recognition_active

        if self.core.is_recognition_active:
            self.status_label.configure(text="Face Recognition Active")
            self.recognize_button.configure(
                text="🛑 Stop",
                fg_color="#E74C3C",
                hover_color="#C0392B"
            )
            recognition_thread = threading.Thread(
                target=self.run_face_recognition,
                daemon=True
            )
            recognition_thread.start()
        else:
            self.status_label.configure(text="Face Recognition Stopped")
            self.recognize_button.configure(
                text="🔍 Start",
                fg_color="#27AE60",
                hover_color="#2ECC71"
            )

    def run_face_recognition(self):
        cap = cv2.VideoCapture(0)

        while self.core.is_recognition_active:
            ret, frame = cap.read()
            if not ret:
                continue

            # Process frame using core functionality
            detected_faces = self.core.process_frame(frame)

            # Draw rectangles and labels on frame
            for face in detected_faces:
                x, y, w, h = face['bbox']
                color = (0, 255, 0) if face['known'] else (0, 0, 255)

                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # Draw name
                cv2.putText(
                    frame,
                    face['name'],
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2
                )

            # Display frame
            cv2.imshow('Face Recognition', frame)

            # Break loop if 'q' pressed or recognition stopped
            if cv2.waitKey(1) & 0xFF == ord('q') or not self.core.is_recognition_active:
                break

        # Clean up
        cap.release()
        cv2.destroyAllWindows()

    def run(self):
        self.mainloop()

# Main execution
if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.run()