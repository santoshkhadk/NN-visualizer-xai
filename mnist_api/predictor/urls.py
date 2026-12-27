from django.urls import path
from .views import predict_digit,correct_digit,explain_digit,reset_model

urlpatterns = [
    path("predict_digit/", predict_digit),
    path("correct_digit/", correct_digit),
    path("reset_model/", reset_model),
    path("explain_digit/", explain_digit),
]