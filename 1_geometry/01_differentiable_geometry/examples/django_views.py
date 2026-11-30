"""Minimal Django view for the waterbomb module.

urls.py:  path("module/", module_view)
GET /module/?gamma=0.6&stage=TMSEB -> geometry JSON.
"""
from django.http import JsonResponse

from waterbomb.symmetric.service import mesh_json


def module_view(request):
    q = {k: v for k, v in request.GET.items()}
    stage = q.pop("stage", "TMSEB")
    try:
        return JsonResponse(mesh_json(q, stage=stage))
    except ValueError as e:
        return JsonResponse({"error": str(e)}, status=422)
