import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("sign_model.h5", compile=False)

# Define the class labels (modify according to your training)
labels = [chr(i) for i in range(65, 91)]  # A-Z

# Initialize main window
root = tk.Tk()
root.title("Sign Language to Text")

# Video capture
cap = cv2.VideoCapture(0)

# GUI layout
video_frame = tk.Frame(root)
video_frame.pack(pady=10)

canvas = tk.Label(video_frame)
canvas.pack()

# Text display
text_label = tk.Label(root, text="Detected Letter:", font=("Arial", 14, "bold"))
text_label.pack()

text_box = tk.Text(root, height=2, width=20, font=("Arial", 32),
                   bg="#f0f0f0", fg="green")
text_box.pack(pady=10)

# --- Utility functions ---

def clear_text():
    text_box.delete(1.0, tk.END)

def save_text():
    file_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                             filetypes=[("Text Files", "*.txt")])
    if file_path:
        with open(file_path, "w") as f:
            f.write(text_box.get(1.0, tk.END))
        messagebox.showinfo("Saved", "Text saved successfully!")

def quit_app():
    root.destroy()
    cap.release()
    cv2.destroyAllWindows()

# --- Prediction function ---
def predict(frame):
    # Define region of interest (ROI)
    x1, y1, x2, y2 = 300, 100, 600, 400
    roi = frame[y1:y2, x1:x2]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)

    # Preprocess for model
    img = cv2.resize(roi, (28, 28))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    class_id = np.argmax(pred)
    letter = labels[class_id]
    return letter

# --- Main loop ---
last_letter = None  # to prevent repetitive printing

def update_frame():
    global last_letter
    ret, frame = cap.read()
    if not ret:
        return

    frame = cv2.flip(frame, 1)
    letter = predict(frame)

    # Print prediction to terminal only if it changes
    if letter != last_letter:
        print(f"Predicted Sign: {letter}")
        last_letter = letter

    # Draw prediction on video
    cv2.putText(frame, f"Prediction: {letter}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)

    # Update Tkinter text box
    text_box.delete(1.0, tk.END)
    text_box.insert(tk.END, f"{letter}")

    # Convert and display frame
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    imgtk = ImageTk.PhotoImage(image=img)
    canvas.imgtk = imgtk
    canvas.configure(image=imgtk)

    root.after(100, update_frame)  # run every 100ms (~10 FPS)

# --- Buttons ---
btn_frame = tk.Frame(root)
btn_frame.pack(pady=10)

tk.Button(btn_frame, text="Clear All", command=clear_text,
          bg="lightyellow", width=15, height=2).grid(row=0, column=0, padx=10)
tk.Button(btn_frame, text="Save to a Text File", command=save_text,
          bg="lightgreen", width=20, height=2).grid(row=0, column=1, padx=10)
tk.Button(btn_frame, text="Quit", command=quit_app,
          bg="tomato", width=10, height=2).grid(row=0, column=2, padx=10)

# Start video loop
update_frame()

root.mainloop()
