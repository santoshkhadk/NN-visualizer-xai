# NN-visualizer-xai
Interactive Neural Network Visualizer demonstrating forward pass, backpropagation, and neuron-level explainability for XOR and small datasets using Python, Django, and React.

## What it does

Draw a digit in the browser and a small 784-128-10 network, written in plain NumPy, classifies it. The web app then lets you:

- **Predict** – see the top 3 digits and their probabilities.
- **Correct** – enter the right digit to run one training step on your drawing. Corrections are kept in memory only: they are never written to disk and reset when the server restarts. **Reset Model** discards them straight away.
- **Explain** – view the 28×28 image the model actually received, a pixel saliency map, the pixel maps and class contributions of the top hidden neurons, Integrated Gradients for pixels and neurons, and the hidden-layer activations.
- **Deactivate neurons** – switch hidden neurons off and watch the output probabilities and every explanation update for the network without them.

## Project layout

| Path | Contents |
| --- | --- |
| `mnist_api/` | Django API: `predict_digit`, `correct_digit`, `reset_model` and `explain_digit` under `/api/` |
| `mnist-ui/` | React + Vite front end |
| `MNISTdataset.ipynb` | Trains the network and saves `mnist_xai_2500.npz` |
| `xor_nn_visualizer.ipynb` | XOR network visualizer (notebook only, not part of the web app) |

## Running it

Start the API (Python 3.12):

```bash
cd mnist_api
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python manage.py runserver
```

Start the front end in a second terminal (Node.js 22):

```bash
cd mnist-ui
npm install
npm run dev
```

Open http://localhost:5173. The front end calls the API at `http://localhost:8000`; to use a different address, set `VITE_API_URL` in `mnist-ui/.env.local`.

## Checks

```bash
cd mnist_api && python manage.py test
cd mnist-ui && npm run lint && npm run build
```
