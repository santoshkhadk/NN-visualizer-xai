import numpy as np
import os
from PIL import Image
import cv2
import base64
from io import BytesIO


class InvalidImageError(ValueError):
    """The submitted canvas image cannot be used as model input."""


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "mnist_xai_2500.npz")

def load_weights():
    data = np.load(model_path)
    return data["W1"], data["b1"], data["W2"], data["b2"]

W1, b1, W2, b2 = load_weights()

def reset_weights():
    """Discards in-memory corrections by reloading the saved weights."""
    global W1, b1, W2, b2
    W1, b1, W2, b2 = load_weights()

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def neuron_mask(deactivate=()):
    """1.0 for active hidden neurons, 0.0 for the ones switched off."""
    mask = np.ones(W1.shape[1])
    for n in deactivate:
        if 0 <= n < mask.size:
            mask[n] = 0.0
    return mask

def predict_top3(X):
    """
    X: numpy array of shape (1, 784), values normalized 0-1
    Returns: list of top 3 (digit, probability) tuples
    """
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2) 

    top3_indices = probs[0].argsort()[::-1][:3] 
    top3_probs = probs[0, top3_indices]

    
    return [(int(digit), float(prob)) for digit, prob in zip(top3_indices, top3_probs)]


def center_and_pad_exact(img, size=28):
    """
    Center the digit and pad to size x size without misalignment.
    Preserves pixel mapping for XAI overlays.
    """
    
    _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)

    ys, xs = np.where(img > 0)
    if len(xs) == 0 or len(ys) == 0:
        digit = img
    else:
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        digit = img[y_min:y_max+1, x_min:x_max+1]

    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    # Use INTER_NEAREST for exact pixel mapping
    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    canvas = np.zeros((size, size), dtype=np.uint8)
    start_x = (size - new_w) // 2
    start_y = (size - new_h) // 2
    canvas[start_y:start_y+new_h, start_x:start_x+new_w] = digit_resized

    # Compute exact centroid shift
    ys, xs = np.where(canvas > 0)
    if len(xs) > 0 and len(ys) > 0:
        cy, cx = ys.mean(), xs.mean()
        shiftx, shifty = int(round(size/2 - cx)), int(round(size/2 - cy))
        M = np.float32([[1, 0, shiftx], [0, 1, shifty]])
        canvas = cv2.warpAffine(canvas, M, (size, size), flags=cv2.INTER_NEAREST)

    return canvas / 255.0  



def preprocess_canvas_image(data_url):
    """
    Converts a base64 React canvas image to:
      - 28x28 grayscale image (for visualization)
      - flattened (1, 784) array (for model input)
    
    Args:
        data_url (str): base64 string from React canvas
    
    Returns:
        tuple: (digit_28x28, digit_flat)
            digit_28x28: 28x28 numpy array, normalized 0-1
            digit_flat: flattened array of shape (1, 784)
    """
    # Decode base64 header
    if not isinstance(data_url, str) or "," not in data_url:
        raise InvalidImageError("Image must be a base64 data URL")
    header, encoded = data_url.split(",", 1)

    # Open image and convert to grayscale
    try:
        data = base64.b64decode(encoded)
        img = Image.open(BytesIO(data)).convert("L")
    except (ValueError, OSError):
        raise InvalidImageError("Image could not be decoded")
    img = np.array(img)

    # Same cut-off center_and_pad_exact uses to separate ink from background
    if not (img > 128).any():
        raise InvalidImageError("Canvas is empty. Draw a digit first.")

    # Center and resize to 28x28
    digit_28x28 = center_and_pad_exact(img)
    # Flatten for model input
    X = digit_28x28.reshape(1, 784)

    return digit_28x28, X

learning_rate=0.1

def train_on_sample(X, y_true):
    """
    X: shape (1,784)
    y_true: int 0-9
    Updates global weights W1,b1,W2,b2 in memory only
    Returns: output probabilities after the update
    """

    global W1, b1, W2, b2

    z1 = X @ W1 + b1
    a1 = relu(z1)

    z2 = a1 @ W2 + b2
    probs = softmax(z2)


    y_onehot = np.zeros((1,10))
    y_onehot[0, y_true] = 1

    dz2 = probs - y_onehot
    dW2 = a1.T @ dz2
    db2 = dz2

    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)

    dW1 = X.T @ dz1
    db1 = dz1

  
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    return softmax(relu(X @ W1 + b1) @ W2 + b2)

    
def saliency_map(X, deactivate=()):
    """
    Args:
        X: Input array (1, 784)
        deactivate: hidden neuron indices to leave out of the network

    Returns:
        importance: pixel importance (28x28)
        probs: output probabilities
        a1: hidden layer activations
    """
    mask = neuron_mask(deactivate)

    # Forward
    z1 = X @ W1 + b1
    a1 = relu(z1) * mask
    z2 = a1 @ W2 + b2
    probs = softmax(z2)

    # Pixel importance (gradient of top class w.r.t input)
    pred_class = np.argmax(probs)
    dz2 = np.zeros_like(z2)
    dz2[0, pred_class] = 1
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0) * mask
    dX = dz1 @ W1.T
    importance = np.abs(dX)


    return importance.reshape(28,28), probs, a1
def neuron_pixel_contributions(X, top_k=3):
    """
    Returns:
        contributions: list of top_k neurons' pixel importance heatmaps
        top_neurons: indices of top_k neurons
    """
    # Forward
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2)
    predicted_class = np.argmax(probs)

    # Find top_k neurons
    top_indices = a1[0].argsort()[::-1][:top_k]

    contributions = []
    for i in top_indices:
        # Contribution of neuron i to predicted class in pixel space
        pixel_contrib = a1[0,i] * W1[:, i]  # shape: 784
        contributions.append(pixel_contrib.reshape(28,28))

    return contributions, top_indices, probs, a1
def neuron_class_contributions(X, top_k=3):
    """
    Returns per-neuron contributions to the predicted class in pixel space.

    Args:
        X: Input array of shape (1, 784)
        top_k: Number of top contributing neurons to return

    Returns:
        top_neuron_maps: list of pixel-level heatmaps (28x28) for top_k neurons
        top_neurons: indices of top_k neurons
        probs: output probabilities
        hidden_activations: hidden layer activations
        predicted_class: integer class predicted
        neuron_class_contribs: contribution of each top neuron to predicted class
    """
    # Forward pass
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2)
    predicted_class = int(np.argmax(probs))

    # Compute contribution of each hidden neuron to predicted class
    neuron_contrib_values = a1[0] * W2[:, predicted_class]  # shape: (hidden_size,)

    # Pick top_k neurons by contribution
    top_indices = neuron_contrib_values.argsort()[::-1][:top_k]

    # Map each top neuron’s contribution back to pixels
    top_neuron_maps = []
    top_neuron_class_contribs = []
    for i in top_indices:
        # Pixel-level map
        pixel_map = neuron_contrib_values[i] * W1[:, i]  # 784
        pixel_map = pixel_map.reshape(28,28)
        pixel_map = pixel_map - np.min(pixel_map)
        pixel_map = pixel_map / (np.max(pixel_map)+1e-8)
        top_neuron_maps.append(pixel_map)
        # Contribution value
        top_neuron_class_contribs.append(float(neuron_contrib_values[i]))

    return top_neuron_maps, top_indices, probs, a1, predicted_class, top_neuron_class_contribs

import numpy as np

def explain_with_deactivation(X, deactivate=[], top_k=3):
    """
    Explains a digit prediction and allows temporary deactivation of selected neurons.
    
    Args:
        X: Input array (1, 784)
        deactivate: List of neuron indices to temporarily zero
        top_k: Number of top neurons to highlight

    Returns:
        Dictionary containing pixel heatmap, neuron maps, top neurons,
        hidden activations, output probabilities, predicted class, neuron contributions
    """
    global W1, b1, W2, b2

    # Forward pass
    z1 = X @ W1 + b1
    a1 = np.maximum(0, z1)  # ReLU

    # Copy hidden activations and deactivate selected neurons
    a1_copy = a1.copy()
    for n in deactivate:
        if 0 <= n < a1_copy.shape[1]:
            a1_copy[0, n] = 0.0

    # Recompute output logits using deactivated hidden activations
    z2 = a1_copy @ W2 + b2
    exp = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
    probs = exp / np.sum(exp, axis=1, keepdims=True)

    predicted_class = int(np.argmax(probs))

    # Compute contribution of each hidden neuron to predicted class
    neuron_contrib_values = a1_copy[0] * W2[:, predicted_class]

    # Pick top_k neurons
    top_indices = neuron_contrib_values.argsort()[::-1][:top_k]

    # Map top neurons’ contribution back to pixels
    top_neuron_maps = []
    top_neuron_class_contribs = []
    for i in top_indices:
        pixel_map = neuron_contrib_values[i] * W1[:, i]
        pixel_map = pixel_map.reshape(28,28)
        pixel_map = pixel_map - np.min(pixel_map)
        pixel_map = pixel_map / (np.max(pixel_map)+1e-8)
        top_neuron_maps.append(pixel_map)
        top_neuron_class_contribs.append(float(neuron_contrib_values[i]))

    # Pixel saliency map of the network with the selected neurons switched off
    pixel_heatmap, _, _ = saliency_map(X, deactivate)
    pixel_heatmap = pixel_heatmap - pixel_heatmap.min()
    pixel_heatmap = pixel_heatmap / (pixel_heatmap.max() + 1e-8)

    return {
        "pixel_heatmap": pixel_heatmap,
        "top_neuron_maps": top_neuron_maps,
        "top_neurons": top_indices,
        "hidden_activations": a1_copy,
        "output_probs": probs,
        "predicted_class": predicted_class,
        "neuron_class_contribs": top_neuron_class_contribs
    }
def integrated_gradients(X, target_class=None, baseline=None, steps=50, top_k=3, deactivate=()):
    """
    Compute Integrated Gradients for input X.
    
    Args:
        X: Input (1,784) numpy array
        target_class: int, class to explain; defaults to model prediction
        baseline: numpy array same shape as X, default all zeros
        steps: number of interpolation steps
        top_k: number of top neurons to highlight
        deactivate: hidden neuron indices to leave out of the network

    Returns:
        dict with:
            pixel_ig: pixel-level attributions (28x28)
            neuron_ig: neuron-level attributions (hidden layer)
            top_neurons_idx: indices of top_k neurons
            top_neurons_ig_maps: pixel-level maps of top_k neurons
    """
    global W1, b1, W2, b2
    
    if baseline is None:
        baseline = np.zeros_like(X)
    
    mask = neuron_mask(deactivate)

    # Forward pass to get prediction if target_class is None
    _, probs, a1 = saliency_map(X, deactivate)
    if target_class is None:
        target_class = int(np.argmax(probs))
    
    # Initialize accumulators
    pixel_gradients = np.zeros_like(X)
    
    # Linear interpolation between baseline and input
    for i in range(steps + 1):
        x_step = baseline + (i / steps) * (X - baseline)
        z1 = x_step @ W1 + b1
        a1_step = relu(z1) * mask
        z2 = a1_step @ W2 + b2

        # Grad of output w.r.t hidden layer
        dz2 = np.zeros_like(z2)
        dz2[0, target_class] = 1
        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0) * mask

        # Grad of output w.r.t input pixels
        dX = dz1 @ W1.T
        pixel_gradients += dX

    # steps + 1 points were sampled along the path, endpoints included
    pixel_ig = (X - baseline) * (pixel_gradients / (steps + 1))

    # The class logit is linear in the hidden activations, so a neuron's
    # integrated gradient is exactly its activation change times its weight
    baseline_a1 = relu(baseline @ W1 + b1) * mask
    neuron_ig = (a1[0] - baseline_a1[0]) * W2[:, target_class]

    # Top_k neurons by IG
    top_neurons_idx = neuron_ig.argsort()[::-1][:top_k]
    top_neurons_ig_maps = []
    for idx in top_neurons_idx:
        pixel_map = neuron_ig[idx] * W1[:, idx]
        pixel_map = pixel_map.reshape(28,28)
        pixel_map = pixel_map - pixel_map.min()
        pixel_map = pixel_map / (pixel_map.max() + 1e-8)
        top_neurons_ig_maps.append(pixel_map)

    return {
        "pixel_ig": pixel_ig.reshape(28,28),
        "neuron_ig": neuron_ig,
        "top_neurons_idx": top_neurons_idx,
        "top_neurons_ig_maps": top_neurons_ig_maps
    }