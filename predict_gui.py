import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
from tensorflow.keras.models import load_model
from scipy.ndimage import center_of_mass, shift

# Load trained model
model = load_model("digit_model.h5")

# Preprocessing function
def preprocess(img_resized):
    arr = np.array(img_resized)
    arr = 255 - arr  # invert (MNIST digits are white on black)

    # Find center of mass
    cy, cx = center_of_mass(arr)
    shift_y, shift_x = np.array(arr.shape) / 2 - [cy, cx]

    # Shift image so digit is centered
    arr = shift(arr, shift=(shift_y, shift_x))

    # Normalize and reshape
    arr = arr.astype('float32') / 255
    arr = arr.reshape(1, 28*28)
    return arr

# Create Tkinter window
window = tk.Tk()
window.title("Handwritten Digit Recognition")

# Canvas for drawing
canvas_width, canvas_height = 200, 200
canvas = tk.Canvas(window, width=canvas_width, height=canvas_height, bg="white")
canvas.pack()

# PIL image to store drawing
image1 = Image.new("L", (canvas_width, canvas_height), color=255)  # grayscale
draw = ImageDraw.Draw(image1)

# Drawing function (smaller brush size for thinner strokes)
def paint(event):
    x1, y1 = (event.x - 4), (event.y - 4)
    x2, y2 = (event.x + 4), (event.y + 4)
    canvas.create_oval(x1, y1, x2, y2, fill="black", width=0)
    draw.ellipse([x1, y1, x2, y2], fill=0)

canvas.bind("<B1-Motion>", paint)

# Prediction function
def predict_digit():
    # Resize to 28x28
    img_resized = image1.resize((28, 28))

    # Apply preprocessing
    img_array = preprocess(img_resized)

    # Predict
    prediction = model.predict(img_array)
    digit = prediction.argmax()
    result_label.config(text=f"Predicted Digit: {digit}")

# Clear canvas function
def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, canvas_width, canvas_height], fill=255)

# Buttons
predict_button = tk.Button(window, text="Predict", command=predict_digit)
predict_button.pack()

clear_button = tk.Button(window, text="Clear", command=clear_canvas)
clear_button.pack()

# Label for result
result_label = tk.Label(window, text="Draw a digit and click Predict")
result_label.pack()

window.mainloop()
