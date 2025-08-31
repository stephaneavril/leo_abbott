# evaluator.py — Abbott / Lipidil (fenofibrato) ONLY
# -------------------------------------------------------------------
# Analiza una simulación Representante ↔ Médico (texto + video opc.)
# Guarda SIEMPRE métricas en BD vía evaluate_and_persist().
# Devuelve: {"public": str, "internal": dict, "level": "alto"|"error"}
# -------------------------------------------------------------------
import os, json, textwrap, unicodedata, re, difflib
from typing import Optional, Dict, List, Tuple
from urllib.parse import urlparse

# OpenCV opcional (no rompe si no está instalado)
try:
    import cv2  # pip install opencv-python-headless
except Exception:
    cv2 = None

import psycopg2
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

# ───────────────────────── Utils base ─────────────────────────

def normalize(txt: str) -> str:
    if not txt:
        return ""
    t = unicodedata.normalize("NFD", txt)
    t = t.encode("ascii", "ignore").decode()
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t

def fuzzy_contains(haystack: str, needle: str, threshold: float = 0.82) -> bool:
    if not needle:
        return False
    if needle in haystack:
        return True
    tokens = haystack.split()
    win = min(max(len(needle.split()) + 4, 8), 40)
    for i in range(0, max(1, len(tokens) - win + 1)):
        segment = " ".join(tokens[i:i+win])
        if difflib.SequenceMatcher(None, segment, needle).ratio() >= threshold:
            return True
    return difflib.SequenceMatcher(None, haystack, needle).ratio() >= max(0.70, threshold - 0.1)

def count_fuzzy_any(nt: str, phrases: List[str], thr: float = 0.82) -> int:
    return sum(1 for p in phrases if fuzzy_contains(nt, p, thr))

# Canonizador simple para Lipidil / fenofibrato (tolerante a ASR)
def canonicalize_products(nt: str) -> str:
    variants = [
        r"\blipidyl\b", r"\blipidi+l\b", r"\blypidil\b",
        r"\bfenofibra?to\b", r"\bfenofibrat[eo]\b", r"\bfenof\b",
    ]
    canon = nt
    for pat in variants:
        canon = re.sub(pat, "lipidil", canon)
    # Asegura mención canónica
    canon = re.sub(r"\blipidil\b", "lipidil", canon)
    return canon

# ───────────────────────── Configuración Abbott ─────────────────────────

KW_LIST = [
    "beneficio", "estudio", "tratamiento", "trigliceridos",
    "fenofibrato", "combinacion", "eficacia", "seguridad",
]
BAD_PHRASES = ["no se", "no tengo idea", "lo invento", "no lo estudie", "no estudie bien", "no conozco", "no me acuerdo"]
LISTEN_KW  = ["entiendo", "comprendo", "veo que", "lo que dices", "si entiendo bien", "parafraseando"]

# Ponderación de conocimiento (editable por Training)
WEIGHTED_KWS: Dict[str, List[str]] = {
    "3pt": [
        "lipidil reduce significativamente los trigliceridos",
        "lipidil en combinacion con estatinas mejora el perfil lipidico",
        "fenofibrato demostrado en pacientes con dislipidemia mixta",
        "lipidil disminuye colesterol no hdl",
        "fenofibrato reduce trigliceridos persistentemente elevados",
    ],
    "2pt": [
        "evidencia clinica lipidil",
        "seguridad renal",
        "seguridad hepatica",
        "perfil de seguridad favorable",
        "prevencion del riesgo cardiovascular",
        "mejora del no hdl",
    ],
    "1pt": [
        "lipidil", "fenofibrato", "control lipidico",
        "dislipidemia", "hipertrigliceridemia", "trigliceridos",
    ],
}

# Puntos dentro de fases del Modelo Abbott – Lipidil
ABBOTT_POINTS: Dict[str, Dict[int, List[str]]] = {
    "apertura": {
        2: [
            "que perfil de pacientes con hipertrigliceridemia atiende con mayor frecuencia",
            "que estrategias utiliza actualmente para el manejo de dislipidemias mixtas",
            "dando seguimiento a mi visita anterior",
        ],
        1: ["buenos dias", "mi nombre es"],
    },
    "persuasion": {
        2: [
            "que caracteristicas considera ideales en un producto para tratar la dislipidemia",
            "cuales son los objetivos de tratamiento en pacientes con hipertrigliceridemia",
            "como considera la combinacion con estatinas en pacientes con trigliceridos altos",
        ]
    },
    "cierre": {
        2: [
            "con base en lo que platicamos considera a lipidil como opcion para pacientes con hipertrigliceridemia",
            "podemos acordar probarlo en un subgrupo de sus pacientes con dislipidemia mixta",
            "acordar siguiente paso",
        ],
        1: ["puedo contar con", "recetas"],
    },
    "preparacion": {2: ["objetivo smart"], 1: ["objetivo de la visita", "mensaje clave", "materiales listos"]},
}

# Rúbrica de producto (señales mínimas por categoría)
PRODUCT_RUBRIC: Dict[str, Dict[str, List[str] | int]] = {
    "mecanismo": {
        "weight": 2,
        "phrases": ["fenofibrato", "ppar", "mejora del perfil lipidico", "reduce trigliceridos", "reduce no hdl"],
    },
    "eficacia": {
        "weight": 3,
        "phrases": [
            "reduce significativamente los trigliceridos",
            "combinacion con estatinas",
            "dislipidemia mixta",
            "mejora del no hdl",
        ],
    },
    "evidencia": {"weight": 2, "phrases": ["evidencia clinica", "estudio", "riesgo cardiovascular"]},
    "uso_posologia": {"weight": 1, "phrases": ["dosis", "posologia", "seguridad renal", "seguridad hepatica"]},
    "diferenciales": {"weight": 1, "phrases": ["perfil de seguridad favorable", "opcion en hipertrigliceridemia persistente"]},
    "mensajes_base": {"weight": 1, "phrases": ["lipidil", "fenofibrato", "trigliceridos"]},
}

PHRASE_MAP: Dict[str, List[str]] = {
    "preparacion": ["objetivo de la visita", "objetivo smart", "materiales", "mensaje clave", "hipertrigliceridemia", "dislipidemia mixta"],
    "apertura": ["perfil de pacientes", "necesidades", "tratamiento actual", "como maneja dislipidemias", "visita anterior"],
    "persuasion": ["reduccion de trigliceridos", "colesterol no hdl", "fenofibrato", "combinacion con estatinas", "evidencia clinica", "riesgo cardiovascular"],
    "cierre": ["probar lipidil", "adoptar en pacientes", "acordar siguiente paso", "recetas", "cuento con usted"],
    "analisis_post": ["autoevaluacion", "objetivos logrados", "seguimiento", "proxima visita", "actualiza"],
}

# ───────────────────────── Scorers ─────────────────────────

def score_weighted_phrases(t: str) -> Dict[str, object]:
    nt = canonicalize_products(normalize(t))
    breakdown, total = [], 0
    for pts_key, phrases in WEIGHTED_KWS.items():
        pts = int(pts_key[0])
        for p in phrases:
            if fuzzy_contains(nt, p, 0.80):
                total += pts
                breakdown.append({"phrase": p, "points": pts})
    return {"total_points": total, "breakdown": breakdown}

def score_model_points(t: str) -> Dict[str, int]:
    nt = canonicalize_products(normalize(t))
    out: Dict[str, int] = {}
    for stage, rules in ABBOTT_POINTS.items():
        s = 0
        for pts, plist in rules.items():
            for p in plist:
                if fuzzy_contains(nt, p, 0.80):
                    s += int(pts)
        out[stage] = s
    out["total"] = sum(v for k, v in out.items() if isinstance(v, int))
    return out

def kw_score_legacy(t: str) -> int:
    nt = canonicalize_products(normalize(t))
    return sum(1 for kw in KW_LIST if fuzzy_contains(nt, kw, 0.84))

def disq_flag(t: str) -> bool:
    nt = normalize(t)
    return any(fuzzy_contains(nt, w, 0.88) for w in BAD_PHRASES)

def product_compliance(t: str) -> Tuple[Dict[str, dict], int]:
    nt = canonicalize_products(normalize(t))
    detail: Dict[str, dict] = {}
    total = 0
    for cat, cfg in PRODUCT_RUBRIC.items():
        weight: int = int(cfg["weight"])
        hits = [p for p in cfg["phrases"] if fuzzy_contains(nt, p, 0.80)]
        score = weight if hits else 0
        total += score
        detail[cat] = {"weight": weight, "hits": hits, "score": score}
    return detail, total

def interaction_quality(t: str) -> Dict[str, object]:
    nt = normalize(t)
    tokens = nt.split()
    length = len(tokens)
    qmarks = t.count("?")
    question_rate = round(qmarks / max(1, length) * 100, 2)
    closing = any(fuzzy_contains(nt, k, 0.80) for k in ["siguiente paso", "podemos acordar", "puedo contar con", "le parece si", "empezar a considerar"])
    objections = any(fuzzy_contains(nt, k, 0.82) for k in ["objecion", "preocupacion", "duda", "reserva"])
    listen_hits = count_fuzzy_any(nt, LISTEN_KW, 0.82)
    listen_level = "Alta" if listen_hits >= 4 else "Moderada" if listen_hits >= 2 else "Baja"
    return {
        "length_tokens": length,
        "question_rate": question_rate,
        "closing_present": closing,
        "objection_handling_signal": objections,
        "active_listening_level": listen_level,
    }

# ───────────────────────── Visual express ─────────────────────────

def visual_analysis(path: str):
    MAX_FRAMES = int(os.getenv("MAX_FRAMES_TO_CHECK", 60))
    try:
        cap = cv2.VideoCapture(path)
        if not cap or not cap.isOpened():
            return "⚠️ No se pudo abrir video.", "Error video", "N/A"
        frontal = total = 0
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        for _ in range(MAX_FRAMES):
            ok, frame = cap.read()
            if not ok:
                break
            total += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces):
                frontal += 1
        cap.release()
        if not total:
            return "⚠️ Sin frames para analizar.", "Sin frames", "0.0%"
        ratio = frontal / total
        pct = f"{ratio*100:.1f}%"
        if ratio >= 0.7:
            return "✅ Buena presencia frente a cámara.", "Correcta", pct
        if ratio > 0:
            return "⚠️ Mejora la visibilidad.", "Mejorar visibilidad", pct
        return "❌ No se detectó rostro.", "No detectado", pct
    except Exception as e:
        return f"⚠️ Error visual: {e}", "Error video", "N/A"

# ───────────────────────── BD ─────────────────────────

def get_db_connection():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is not set!")
    parsed = urlparse(database_url)
    return psycopg2.connect(
        database=parsed.path[1:], user=parsed.username, password=parsed.password,
        host=parsed.hostname, port=parsed.port, sslmode="require",
    )

# ───────────────────────── Compacto p/ RH ─────────────────────────

def _risk_from_score(score_14: int) -> str:
    if score_14 <= 4: return "ALTO"
    if score_14 <= 9: return "MEDIO"
    return "BAJO"

def _build_compact(user_text: str, internal: dict) -> dict:
    legacy_8 = internal.get("knowledge_score_legacy_num") or 0
    avg_phase_1_3 = (internal.get("kpis") or {}).get("avg_phase_score_1_3", 1.0)
    phase_0_6 = max(0, min(6, round((avg_phase_1_3 - 1) * (6 / 2))))
    score_14 = int(max(0, min(14, legacy_8 + phase_0_6)))

    iq = internal.get("interaction_quality", {}) or {}
    davinci = internal.get("abbott_points", {}) or {}

    strengths = []
    if (internal.get("product_claims") or {}).get("product_score_total", 0) >= 3:
        strengths.append("Conoce beneficios y posicionamiento de Lipidil")
    if iq.get("active_listening_level") in ("Alta", "Moderada"):
        strengths.append(f"Escucha activa {iq.get('active_listening_level').lower()}")
    if iq.get("closing_present"):
        strengths.append("Incluyó cierre con siguiente paso")

    opportunities = []
    if legacy_8 < 5:
        opportunities.append("Refuerza mensajes clave y evidencia clínica (triglicéridos, no-HDL)")
    if not iq.get("closing_present"):
        opportunities.append("Cierra la visita con un acuerdo concreto")
    if (davinci.get("apertura", 0) + davinci.get("persuasion", 0)) < 3:
        opportunities.append("Profundiza en apertura/persuasión con preguntas y beneficios")

    coaching_3 = []
    if opportunities:
        coaching_3.append("Define 1 objetivo SMART para la próxima visita")
    coaching_3.append("Usa 2–3 frases clínicas con respaldo de estudio")
    coaching_3.append("Formula 3 preguntas para explorar el perfil de pacientes")

    frase_guia = "Propón: '¿Le parece considerar Lipidil en pacientes con TG >200 mg/dL y revisamos resultados en 4 semanas?'"
    kpis = [
        f"Score 0–14: {score_14}",
        f"Escucha activa: {iq.get('active_listening_level','N/D')}",
        f"Señales de fases: {internal.get('abbott_points',{}).get('total',0)}",
    ]

    rh_text = (
        f"Sesión: {score_14}/14; riesgo { _risk_from_score(score_14) }. "
        f"Fortalezas: {', '.join(strengths) or '—'}. "
        f"Oportunidades: {', '.join(opportunities) or '—'}. "
        f"Coaching: {', '.join(coaching_3)}."
    )
    user_text_summary = (
        "Buen avance. Refuerza evidencia (TG y no-HDL), plantea un objetivo SMART y acuerda un siguiente paso concreto."
    )

    return {
        "score_14": score_14,
        "risk": _risk_from_score(score_14),
        "strengths": strengths,
        "opportunities": opportunities,
        "coaching_3": coaching_3,
        "frase_guia": frase_guia,
        "kpis": kpis,
        "rh_text": rh_text,
        "user_text": user_text_summary,
    }

# ───────────────────────── Blindaje interno ─────────────────────────

def _validate_internal(internal: dict, user_text: str) -> dict:
    internal = internal or {}
    # Mínimos
    internal.setdefault("knowledge_score_legacy", f"{kw_score_legacy(user_text)}/8")
    internal.setdefault("knowledge_score_legacy_num", kw_score_legacy(user_text))
    internal.setdefault("product_claims", {"detail": {}, "product_score_total": 0})
    internal.setdefault("interaction_quality", {})
    if "kpis" not in internal:
        internal["kpis"] = {"avg_score": 0.0, "avg_phase_score_1_3": 1.0, "avg_steps_pct": 0.0, "legacy_count": kw_score_legacy(user_text)}
    if "compact" not in internal:
        internal["compact"] = _build_compact(user_text, internal)
    return internal

# ───────────────────────── Evaluador principal ─────────────────────────

def evaluate_interaction(user_text: str, leo_text: str, video_path: Optional[str] = None) -> Dict[str, object]:
    # Visual
    vis_pub, vis_int, vis_pct = (
        visual_analysis(video_path)
        if video_path and cv2 and os.path.exists(video_path)
        else ("⚠️ Sin video disponible.", "No evaluado", "N/A")
    )

    # Flags de fases (5)
    def step_flag(step_kw: List[str]) -> bool:
        nt = canonicalize_products(normalize(user_text))
        return any(fuzzy_contains(nt, p, 0.80) for p in step_kw)

    sales_model_flags = {step: step_flag(kws) for step, kws in PHRASE_MAP.items()}
    steps_applied_count = sum(sales_model_flags.values())
    steps_applied_pct = round(100.0 * steps_applied_count / 5.0, 1)

    # Puntuaciones
    weighted   = score_weighted_phrases(user_text)
    model_pts  = score_model_points(user_text)
    legacy_8   = kw_score_legacy(user_text)
    iq         = interaction_quality(user_text)
    prod_detail, prod_total = product_compliance(user_text)

    # Señal de bajo diálogo
    nt = normalize(user_text)
    min_tokens = 25
    min_signals = (iq["question_rate"] > 0.15) or (steps_applied_count >= 2)
    low_dialogue_note = (len(nt.split()) < min_tokens) or not min_signals

    # GPT (resumen + valoración por fases)
    try:
        SYSTEM_PROMPT = textwrap.dedent("""
            Eres un coach-evaluador senior (industria farmacéutica).
            Producto: Lipidil (fenofibrato) – Abbott. Indicación: dislipidemias / hipertrigliceridemia.
            Evalúa 5 fases del Modelo Abbott – Lipidil: (1) Preparación (2) Apertura (3) Persuasión (4) Cierre (5) Análisis posterior.
            Devuelve JSON con: public_summary (≤120 palabras, positivo) y internal_analysis con calificación por fase:
            "Excelente" | "Bien" | "Necesita Mejora". Menciona si el objetivo fue SMART si aplica. No inventes evidencia.
        """).strip()

        FORMAT_GUIDE = textwrap.dedent("""
        {
          "public_summary": "<máx 120 palabras, tono positivo y constructivo>",
          "internal_analysis": {
            "overall_evaluation": "<2-3 frases, menciona si el objetivo fue SMART si aplica>",
            "Modelo_Abbott_Lipidil": {
              "preparacion": "Excelente | Bien | Necesita Mejora",
              "apertura": "Excelente | Bien | Necesita Mejora",
              "persuasion": "Excelente | Bien | Necesita Mejora",
              "cierre": "Excelente | Bien | Necesita Mejora",
              "analisis_post": "Excelente | Bien | Necesita Mejora"
            }
          }
        }
        """).strip()

        convo = f"--- Participante (representante) ---\n{user_text}\n--- Médico (Leo) ---\n{leo_text or '(sin diálogo)'}"

        completion = client.chat.completions.create(
            model=os.getenv("OPENAI_GPT_MODEL", "gpt-4o-mini"),
            response_format={"type": "json_object"},
            timeout=40,
            messages=[{"role": "system", "content": SYSTEM_PROMPT + "\n" + FORMAT_GUIDE},
                      {"role": "user", "content": convo}],
            temperature=0.4,
        )
        gpt_json     = json.loads(completion.choices[0].message.content)
        gpt_public   = gpt_json.get("public_summary", "")
        gpt_internal = gpt_json.get("internal_analysis", {})
        level = "alto"
    except (OpenAIError, json.JSONDecodeError, Exception) as e:
        gpt_public = "Buen esfuerzo. Refuerza la estructura por fases (Abbott–Lipidil), usa evidencia concreta (TG, no-HDL, combinación con estatinas) y cierra con un siguiente paso claro."
        gpt_internal = {
            "overall_evaluation": f"Evaluación limitada por conectividad ({e}); se generan métricas internas objetivas.",
            "Modelo_Abbott_Lipidil": {
                "preparacion": "Necesita Mejora",
                "apertura": "Necesita Mejora",
                "persuasion": "Necesita Mejora",
                "cierre": "Necesita Mejora",
                "analisis_post": "Necesita Mejora",
            }
        }
        level = "error"

    # KPI promedio (1–3 → 0–10)
    MAP_Q2N = {"Excelente": 3, "Bien": 2, "Necesita Mejora": 1}
    md = gpt_internal.get("Modelo_Abbott_Lipidil", {}) or {}
    md_scores = [
        MAP_Q2N.get(md.get("preparacion",   "Necesita Mejora"), 1),
        MAP_Q2N.get(md.get("apertura",      "Necesita Mejora"), 1),
        MAP_Q2N.get(md.get("persuasion",    "Necesita Mejora"), 1),
        MAP_Q2N.get(md.get("cierre",        "Necesita Mejora"), 1),
        MAP_Q2N.get(md.get("analisis_post", "Necesita Mejora"), 1),
    ]
    avg_phase_score_1_3 = round(sum(md_scores) / 5.0, 2)
    avg_score_0_10      = round((avg_phase_score_1_3 - 1) * (10 / 2), 1)

    internal_summary = {
        "overall_training_summary": gpt_internal.get("overall_evaluation", ""),
        "knowledge_score_legacy": f"{legacy_8}/8",
        "knowledge_score_legacy_num": legacy_8,
        "knowledge_weighted_total_points": weighted["total_points"],
        "knowledge_weighted_breakdown": weighted["breakdown"],

        "visual_presence": vis_int,
        "visual_percentage": vis_pct,

        "abbott_step_flags": {
            **{k: ("✅" if v else "❌") for k, v in sales_model_flags.items() },
            "steps_applied_count": f"{steps_applied_count}/5",
            "steps_applied_pct": steps_applied_pct,
        },
        "abbott_points": model_pts,

        "product_claims": {"detail": prod_detail, "product_score_total": prod_total},
        "interaction_quality": iq,

        "active_listening_simple_detection": iq["active_listening_level"],
        "disqualifying_phrases_detected": disq_flag(user_text),

        "gpt_detailed_feedback": {
            "overall_evaluation": gpt_internal.get("overall_evaluation", ""),
            "Modelo_Abbott_Lipidil": md
        },

        "kpis": {
            "avg_score": avg_score_0_10,
            "avg_phase_score_1_3": avg_phase_score_1_3,
            "avg_steps_pct": steps_applied_pct,
            "legacy_count": legacy_8,
        }
    }

    # Compacto RH
    internal_summary["compact"] = _build_compact(user_text, internal_summary)

    # Público (diplomático)
    extra_line = "• Refuerza preguntas y estructura por fases." if (len(nt.split()) < 25) else "• Mantén la estructura y refuerza evidencias."
    public_block = textwrap.dedent(f"""
        {gpt_public}

        {vis_pub}

        Áreas sugeridas:
        • Refuerza el modelo Abbott – Lipidil en cada interacción.
        • Usa evidencia clínica concreta (triglicéridos, no-HDL, combinación con estatinas).
        • Practica manejo de objeciones con preguntas abiertas.
        {extra_line}
    """).strip()

    # Blindaje
    internal_summary = _validate_internal(internal_summary, user_text)

    return {"public": public_block, "internal": internal_summary, "level": level}

# ───────────────────────── Persistencia ─────────────────────────

def evaluate_and_persist(session_id: int, user_text: str, leo_text: str, video_path: Optional[str] = None) -> Dict[str, object]:
    result = evaluate_interaction(user_text, leo_text, video_path)
    internal = _validate_internal(result.get("internal"), user_text)

    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE interactions SET evaluation_rh = %s WHERE id = %s",
                (json.dumps(internal), int(session_id))
            )
        conn.commit()
    except Exception:
        result["level"] = "error"
        result["public"] += "\n\n⚠️ No se pudo registrar el análisis en BD."
    finally:
        if conn:
            conn.close()
    return result
