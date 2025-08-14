from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from .classify.classify import classify_spectrum

# Create your views here.

@csrf_exempt
def classify(request):
    if request.method == 'GET':
        classify_result = classify_spectrum(request)
        return JsonResponse({"status": classify_result})
    