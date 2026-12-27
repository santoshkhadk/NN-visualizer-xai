import json
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from .ml_model import InvalidImageError, preprocess_canvas_image, predict_top3, train_on_sample, reset_weights, explain_with_deactivation, integrated_gradients


class BadRequest(Exception):
    pass


def parse_body(request):
    try:
        data = json.loads(request.body)
    except ValueError:
        raise BadRequest("Request body must be valid JSON")
    if not isinstance(data, dict):
        raise BadRequest("Request body must be a JSON object")
    return data


def bad_request(error):
    return JsonResponse({"error": str(error)}, status=400)


@csrf_exempt
def predict_digit(request):
    if request.method == "POST":
        try:
            data = parse_body(request)
            data_url = data.get("image")  

            if not data_url:
                return JsonResponse({"error": "No image provided"}, status=400)

            digit_28x28, X = preprocess_canvas_image(data_url) 

            top3 = predict_top3(X)

          
            response = [{"digit": digit, "probability": round(prob, 4)} for digit, prob in top3]

            return JsonResponse({"predictions": response})

        except (BadRequest, InvalidImageError) as e:
            return bad_request(e)
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({"error": "Invalid request"}, status=400)
@csrf_exempt
def correct_digit(request):
    if request.method == "POST":
        try:
            data = parse_body(request)

            data_url = data.get("image")
            label = data.get("label")

            if not data_url:
                return JsonResponse({"error": "No image"}, status=400)
            if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label <= 9:
                return JsonResponse({"error": "Label must be an integer 0-9"}, status=400)

            _, X = preprocess_canvas_image(data_url)

            probs = train_on_sample(X, label)

            return JsonResponse({
                "message": "Model trained in real-time",
                "new_prediction": int(probs.argmax())
            })

        except (BadRequest, InvalidImageError) as e:
            return bad_request(e)
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({"error": "Invalid request"}, status=400)
@csrf_exempt
def reset_model(request):
    if request.method == "POST":
        reset_weights()
        return JsonResponse({"message": "Model reset to the saved weights"})

    return JsonResponse({"error": "Invalid request"}, status=400)
@csrf_exempt
def explain_digit(request):
    if request.method == "POST":
        try:
            data = parse_body(request)
            img = data.get("image")
            deactivate = data.get("deactivate_neurons", [])

            if not img:
                return JsonResponse({"error": "No image provided"}, status=400)
            if not isinstance(deactivate, list) or any(
                isinstance(n, bool) or not isinstance(n, int) for n in deactivate
            ):
                return JsonResponse({"error": "deactivate_neurons must be a list of neuron indices"}, status=400)

            # Preprocess image
            digit_28x28, X = preprocess_canvas_image(img)

            # 1️⃣ Existing deactivation-based explanation
            explanation = explain_with_deactivation(X, deactivate=deactivate, top_k=3)

            # 2️⃣ Integrated Gradients explanation
         # ensure this function is imported
            ig_result = integrated_gradients(X, top_k=3, deactivate=deactivate)

# Merge into your explanation dict

           
            # Convert numpy arrays to lists for JSON
            explanation["pixel_heatmap"] = explanation["pixel_heatmap"].tolist()
            explanation["top_neuron_maps"] = [m.tolist() for m in explanation["top_neuron_maps"]]
            explanation["top_neurons"] = explanation["top_neurons"].tolist()
            explanation["hidden_activations"] = explanation["hidden_activations"].tolist()
            explanation["output_probs"] = explanation["output_probs"].tolist()
            explanation["predicted_class"] = int(explanation["predicted_class"])

            explanation["pixel_ig"] = ig_result["pixel_ig"].tolist()
            explanation["neuron_ig"] = ig_result["neuron_ig"].tolist()
            explanation["top_neurons_ig_idx"] = ig_result["top_neurons_idx"].tolist()
            explanation["top_neurons_ig_maps"] = [ m.tolist() for m in ig_result["top_neurons_ig_maps"]]
            return JsonResponse({
                "explanation": explanation,
                "processed_image": digit_28x28.tolist(),
            })

        except (BadRequest, InvalidImageError) as e:
            return bad_request(e)
        except Exception as e:
            print("Explain Error:", e)
            return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({"error": "Invalid request"}, status=400)