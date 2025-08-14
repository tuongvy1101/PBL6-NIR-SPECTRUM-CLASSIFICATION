from rest_framework import serializers

class SpectrumSerializer(serializers.Serializer):
    data = serializers.ListField(
        child=serializers.FloatField(), 
        allow_empty=False
    )
