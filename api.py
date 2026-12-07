import base64
import logging
from typing import Optional

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from config import Config, DEPTH_RANGE
from encoder import encode_text
from pipeline import process, visualize

log = logging.getLogger("uvicorn.error")

# limit rozmiaru pliku w bajtach
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="Braille <-> polski")

DEFAULTS = Config()



@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):

    log.exception("Błąd na %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Wewnętrzny błąd serwera. Spróbuj ponownie."},
    )


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # zamiast angielskiego automatycznego 422 — czytelny komunikat po polsku
    errors = exc.errors()
    msg = errors[0].get("msg", "nieprawidłowe dane") if errors else "nieprawidłowe dane"
    return JSONResponse(
        status_code=422,
        content={"detail": f"Nieprawidłowe dane: {msg}"},
    )




class EncodeRequest(BaseModel):
    text: str = Field(max_length=50_000)
    width: int = Field(32, ge=2, le=100, description="komórek w linii")
    rows: int = Field(25, ge=1, le=100, description="linii na stronie")
    title: str = Field("Braille", max_length=200)




@app.post("/encode")
def encode(req: EncodeRequest):
    try:
        b = encode_text(req.text, req.width)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"unicode": b.unicode(), "pef": b.pef(req.rows, req.title), "skipped": b.skipped}


@app.post("/decode")
def decode(
    file: UploadFile = File(...),
    depth: float = Query(
        DEFAULTS.depth_frac,
        ge=DEPTH_RANGE[0], le=DEPTH_RANGE[1],
        description="mniej = luźniejszy próg kropek",
    ),
    split: bool = Query(DEFAULTS.split_blobs, description="rozdzielaj zlane kropki"),
    preview: bool = Query(False, description="dołącz obraz z zaznaczonymi komórkami (JPEG, base64)"),
):
    # odczyt MAX_UPLOAD + 1 bajtów: wykrywa przekroczenie limitu bez wczytywania całego pliku
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Plik jest za duży.")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "To nie jest poprawny obraz.")

    # ValueError = złe dane wejściowe (422), cv2.error = obrazu nie da się przetworzyć (400),
    # wszystko inne spada do globalnego handlera (500 z logiem)
    try:
        result, work, xy, _ = process(img, Config(depth_frac=depth, split_blobs=split))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except cv2.error:
        log.warning("cv2.error przy /decode, rozmiar obrazu: %s", img.shape)
        raise HTTPException(400, "Nie udało się przetworzyć obrazu.")

    out = {
        "text": result.text,
        "angle": result.angle,
        "dot_spacing": result.d,
        # dots: numery punktów komórki (1-6)
        "lines": [
            [
                {
                    "dots": "".join(str(i + 1) for i, v in enumerate(c.pattern) if v),
                    "char": c.char,
                    "bbox": [round(v, 1) for v in c.bbox],
                }
                for c in line
            ]
            for line in result.lines
        ],
    }
    if preview:
        vis = visualize(work, xy, result)
        ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise HTTPException(500, "Nie udało się utworzyć podglądu.")
        out["preview"] = {
            "jpeg_base64": base64.b64encode(jpg.tobytes()).decode(),
            "width": vis.shape[1],
            "height": vis.shape[0],
        }
    return out