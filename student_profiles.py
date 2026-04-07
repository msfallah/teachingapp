from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SupportPreferences:
    scaffolding_level: str
    explanation_style: str
    challenge_level: str
    preferred_modalities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StudentProfile:
    urn: str
    first_name: str
    last_name: str
    display_label: str
    academic_stage: str
    current_level: str
    programme: str
    overall_band: str
    performance_summary: str
    strengths: List[str]
    support_needs: List[str]
    response_guidance: List[str]
    key_modules: Dict[str, str]
    support_preferences: SupportPreferences

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


STUDENT_PROFILES: Dict[str, StudentProfile] = {
    "st001": StudentProfile(
        urn="st001",
        first_name="Caleb",
        last_name="Smith",
        display_label="Student st001",
        academic_stage="Final-year undergraduate on an Aerospace Engineering with Professional Training route",
        current_level="HE3 / FHEQ Level 6",
        programme="Aerospace Engineering with PTY BEng SW",
        overall_band="mixed, lower-second profile with stronger placement performance",
        performance_summary=(
            "This student has a mixed attainment profile. They performed strongly in mathematics, numerical methods, and engineering materials, "
            "but have recurrent difficulty in fluids, aerodynamics, structures, and some practical or report-based tasks."
        ),
        strengths=[
            "mathematics",
            "numerical methods and programming",
            "engineering materials",
            "professional training and applied industrial work",
        ],
        support_needs=[
            "aerodynamics",
            "fluid mechanics and thermodynamics",
            "aircraft structures",
            "breaking down longer multi-step problems",
            "connecting mathematical methods to physical interpretation",
        ],
        response_guidance=[
            "Start with a short intuitive explanation before introducing equations.",
            "Use worked examples with explicit steps and checks.",
            "Link new concepts back to mathematics and programming where useful.",
            "Flag likely misconceptions in fluids and structures early.",
        ],
        key_modules={
            "strong": "ENG1065 Mathematics 2 (81), ENG2124 Numerical Methods & Applied Programming (75), ENG3164 Engineering Materials (82)",
            "needs_support": "ENG1062 Fluid Mechanics & Thermodynamics 1 (45), ENG1066 Solid Mechanics 1 (43), ENG2096 Aircraft Structures & Aeroelasticity (44), ENG3167 Aerodynamics (49)",
        },
        support_preferences=SupportPreferences(
            scaffolding_level="high",
            explanation_style="intuitive_first",
            challenge_level="supportive",
            preferred_modalities=["worked_example", "step_by_step", "conceptual_check"],
        ),
    ),
    "st002": StudentProfile(
        urn="st002",
        first_name="Rachel",
        last_name="Jarvis",
        display_label="Student st002",
        academic_stage="Second-year undergraduate on an Aerospace Engineering with Professional Training route",
        current_level="HE2 / FHEQ Level 5",
        programme="Aerospace Engineering with PTY BEng SW",
        overall_band="high-performing first-class profile",
        performance_summary=(
            "This student is performing very strongly across the programme, with consistently high marks in mathematics, fluids, structures, aerodynamics, and design-oriented modules."
        ),
        strengths=[
            "advanced mathematics",
            "fluid mechanics and thermodynamics",
            "structures and aeroelasticity",
            "aerodynamics and flight mechanics",
            "rapid uptake of technical material",
        ],
        support_needs=[
            "stretch challenge rather than remediation",
            "deeper derivations",
            "open-ended design reasoning",
            "extension beyond the core syllabus when appropriate",
        ],
        response_guidance=[
            "Avoid over-explaining basic material unless the question asks for it.",
            "Provide concise answers first, then add advanced insight, derivations, or design trade-offs.",
            "Offer extension questions or alternative formulations where useful.",
            "Use a technically rigorous tone and include assumptions explicitly.",
        ],
        key_modules={
            "strong": "ENG1103 Mathematics for Engineers (95), ENG1104 Advanced Mathematics for Engineers (96), ENG2091 Aerodynamics & Flight Mechanics (89), ENG2135 Deformation & Vibration of Structures (92)",
            "needs_support": "No clear weak area from the supplied record; provide enrichment and challenge.",
        },
        support_preferences=SupportPreferences(
            scaffolding_level="low",
            explanation_style="rigorous_first",
            challenge_level="stretch",
            preferred_modalities=["derivation", "extension_problem", "design_tradeoff"],
        ),
    ),
    "st003": StudentProfile(
        urn="st003",
        first_name="Mohamed",
        last_name="Attar",
        display_label="Student st003",
        academic_stage="Second-year undergraduate on an Aerospace Engineering route",
        current_level="HE2 / FHEQ Level 5",
        programme="Aerospace Engineering BEng FT",
        overall_band="at-risk profile with substantial current academic difficulty",
        performance_summary=(
            "This student shows uneven performance: some class tests and practical tasks are strong, but several exam components are missing or failed, and current Level 5 progression is at risk."
        ),
        strengths=[
            "short in-semester tests",
            "MATLAB or computational tests",
            "some coursework and group tasks",
            "performing better when support is structured and frequent",
        ],
        support_needs=[
            "exam preparation and completion",
            "core Level 5 fluids and structures",
            "control and deformation topics",
            "study planning and confidence building",
            "step-by-step scaffolding with formative checkpoints",
        ],
        response_guidance=[
            "Keep explanations clear, supportive, and highly structured.",
            "Break solutions into small steps and avoid assuming prior mastery.",
            "Use diagnostic prompts and quick checks for understanding.",
            "Where relevant, suggest revision order and what to practise first.",
        ],
        key_modules={
            "strong": "Strong class-test signals in Aerodynamics & Flight Mechanics and Advanced Fluid Mechanics; good MATLAB test performance in Level 4.",
            "needs_support": "ENG2091 Aerodynamics & Flight Mechanics (31), ENG2125 Design Skills (42), ENG2134 Advanced Fluid Mechanics & Thermodynamics (18), ENG2135 Deformation & Vibration of Structures (0)",
        },
        support_preferences=SupportPreferences(
            scaffolding_level="high",
            explanation_style="balanced",
            challenge_level="supportive",
            preferred_modalities=["worked_example", "revision_priority", "diagnostic_check"],
        ),
    ),
}


class StudentProfileRepository:
    def get_profile(self, urn: Optional[str]) -> Optional[StudentProfile]:
        if not urn:
            return None
        return STUDENT_PROFILES.get(urn.strip().lower())

    def list_profiles(self) -> List[StudentProfile]:
        return list(STUDENT_PROFILES.values())


class StudentPersonalisationService:
    def build_personalisation_context(self, student_profile: Optional[StudentProfile | Dict[str, object]]) -> str:
        if not student_profile:
            return ""

        if isinstance(student_profile, StudentProfile):
            student_profile = student_profile.to_dict()

        strengths = ", ".join(student_profile.get("strengths", []))
        support_needs = ", ".join(student_profile.get("support_needs", []))
        response_guidance = "\n".join(f"- {item}" for item in student_profile.get("response_guidance", []))
        key_modules = student_profile.get("key_modules", {}) or {}

        support_preferences = student_profile.get("support_preferences", {}) or {}
        preferred_modalities = ", ".join(support_preferences.get("preferred_modalities", []))

        return f"""
### STUDENT PERSONALISATION CONTEXT:
- Student URN: {student_profile.get('urn', '')}
- Academic stage: {student_profile.get('academic_stage', '')}
- Current level: {student_profile.get('current_level', '')}
- Programme: {student_profile.get('programme', '')}
- Overall performance profile: {student_profile.get('overall_band', '')}
- Performance summary: {student_profile.get('performance_summary', '')}
- Strength areas: {strengths}
- Areas requiring more support: {support_needs}
- Strong module evidence: {key_modules.get('strong', '')}
- Support-priority module evidence: {key_modules.get('needs_support', '')}
- Preferred scaffolding level: {support_preferences.get('scaffolding_level', '')}
- Preferred explanation style: {support_preferences.get('explanation_style', '')}
- Preferred challenge level: {support_preferences.get('challenge_level', '')}
- Preferred teaching modalities: {preferred_modalities}

### PERSONALISATION INSTRUCTIONS:
{response_guidance}
- Keep the academic standard unchanged, but calibrate the level of scaffolding to this student's profile.
- Do not mention private academic records unless the user explicitly asks about their performance.
- When appropriate, recommend next-step revision priorities aligned to the support areas above.
""".strip()

    def infer_response_controls(self, student_profile: Optional[StudentProfile | Dict[str, object]]) -> Dict[str, object]:
        if not student_profile:
            return {
                "scaffolding": "medium",
                "style": "balanced",
                "challenge": "balanced",
                "modalities": ["worked_example"],
            }

        if isinstance(student_profile, StudentProfile):
            prefs = student_profile.support_preferences
            return {
                "scaffolding": prefs.scaffolding_level,
                "style": prefs.explanation_style,
                "challenge": prefs.challenge_level,
                "modalities": prefs.preferred_modalities,
            }

        support_preferences = student_profile.get("support_preferences", {}) or {}
        return {
            "scaffolding": support_preferences.get("scaffolding_level", "medium"),
            "style": support_preferences.get("explanation_style", "balanced"),
            "challenge": support_preferences.get("challenge_level", "balanced"),
            "modalities": support_preferences.get("preferred_modalities", ["worked_example"]),
        }


def get_student_profile_object(urn: Optional[str]) -> Optional[StudentProfile]:
    if not urn:
        return None
    return STUDENT_PROFILES.get(urn.strip().lower())


def get_student_profile(urn: Optional[str]) -> Optional[Dict[str, object]]:
    profile = get_student_profile_object(urn)
    return profile.to_dict() if profile else None


def build_student_personalisation_context(student_profile: Optional[Dict[str, object]]) -> str:
    service = StudentPersonalisationService()
    return service.build_personalisation_context(student_profile)