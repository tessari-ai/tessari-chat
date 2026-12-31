//! Canonical photo prompt constant tables (templates, filenames and label vocabularies).
//! Kept in sync with golden prompt fixtures verified by unit tests.

pub const SIZES: [(&str, u32, u32); 8] = [
    ("Instagram 4:5 (1024×1280)", 1024, 1280),
    ("Instagram 1:1 (1024×1024)", 1024, 1024),
    ("Instagram Story 9:16 (864×1536)", 864, 1536),
    ("1024×1024 (1:1)", 1024, 1024),
    ("1344×768 (16:9)", 1344, 768),
    ("768×1344 (9:16)", 768, 1344),
    ("1184×864 (4:3)", 1184, 864),
    ("864×1184 (3:4)", 864, 1184),
];

pub const VIDEO_SIZES: [(&str, u32, u32); 4] = [
    ("832×480 (16:9, 480p)", 832, 480),
    ("480×832 (9:16, вертикаль)", 480, 832),
    ("512×512 (квадрат)", 512, 512),
    ("1024×576 (16:9, тяжело)", 1024, 576),
];

pub const VIDEO_EDIT_SIZES: [(&str, u32, u32); 6] = [
    ("Instagram 4:5 (768×960)", 768, 960),
    ("Instagram 1:1 (768×768)", 768, 768),
    ("Instagram Story 9:16 (480×864)", 480, 864),
    ("864×480 (16:9, 480p)", 864, 480),
    ("480×832 (9:16, 480p)", 480, 832),
    ("512×512 (квадрат, быстро)", 512, 512),
];

pub const VIDEO_DURATIONS: [(&str, u32); 3] = [
    ("2 сек (33 кадра @16fps)", 33),
    ("3 сек (49 кадров)", 49),
    ("5 сек (81 кадр)", 81),
];

pub const COMPOSITION_RULES: [&str; 10] = [
    "STRICT COMPOSITION: rule-of-thirds composition, the woman positioned on the far left vertical third of the frame, her body and gaze turned toward the right, looking into the open room on the right two-thirds of the frame (lead room on the right)",
    "STRICT COMPOSITION: rule-of-thirds composition, the woman positioned on the far right vertical third of the frame, her body and gaze turned toward the left, looking into the open room on the left two-thirds of the frame (lead room on the left)",
    "STRICT COMPOSITION: golden ratio phi-grid composition, her eyes and face placed on the lower-right golden intersection (about 62% from the left, 62% from the top), body angled diagonally toward the open upper-left space",
    "STRICT COMPOSITION: golden ratio composition, her face and eyes placed on the upper-left golden intersection (about 38% from the left, 38% from the top), looking toward the right into the open space on the right, soft blurred foreground at the bottom",
    "STRICT COMPOSITION: high-angle shot looking down from above at a 30-degree tilt, the woman placed on the lower-left third and looking up toward camera, floor texture and props filling the right two-thirds",
    "STRICT COMPOSITION: low-angle shot from knee or hip height looking slightly up, the woman placed on the left third and looking toward the right, tall vertical lines of the background filling the right third",
    "STRICT COMPOSITION: leading lines from a path, boards or architecture converging toward the woman on the right third, her body and gaze directed toward the left along the lines",
    "STRICT COMPOSITION: natural foreground framing with softly blurred leaves, flowers or fabric at the edges, the woman off-center on the left third and looking toward the right into the open space",
    "STRICT COMPOSITION: generous negative space composition, the woman occupying only the left third of the frame and looking toward the right, rich atmospheric bokeh filling the entire right two-thirds",
    "STRICT COMPOSITION: layered depth composition with a softly blurred foreground object on the right third, the woman sharp on the left third looking toward the right past the foreground into open space",
];

pub const PHOTOSHOOT_SHOTS: [&str; 20] = [
    "wide establishing shot, standing near the main window or key light source of the location, relaxed posture",
    "medium waist-up shot, seated at a desk, table or console in the same location, body angled three-quarters to camera, looking off-camera",
    "close-up portrait leaning against a wall or headboard, natural relaxed shoulders, soft background bokeh",
    "side profile tracking shot, walking slowly through the space, natural candid mid-step movement",
    "seated on a bed, sofa or bench, leaning back on one arm, legs comfortably angled, relaxed candid expression",
    "sitting or reclining on a rug, cushion or lounge spot, looking up toward camera with a soft smile",
    "full-body shot in a different corner of the same location, adjusting hair or outfit collar, natural unposed stance",
    "chest-up close-up in soft directional light, looking down or to the side thoughtfully, shallow depth of field",
    "candid mid-turn shot as if just called by name, dynamic posture, natural smile or focused gaze",
    "over-the-shoulder shot from behind-left, looking back toward camera, environmental context in the foreground",
    "three-quarter back view looking over the shoulder, hands relaxed at sides, soft rim light on hair",
    "candid seated at a window sill or low ledge, knees drawn up or legs crossed, gazing out into soft light",
    "walking away from camera down a hallway or path, glancing back naturally mid-stride",
    "medium shot leaning forward on a table or railing with both forearms, engaged eye contact with camera",
    "close-up detail portrait from a high side angle, head slightly tilted, natural relaxed expression",
    "full-body seated on a chair turned sideways, one arm resting on the chair back, legs angled to the side",
    "dynamic candid adjusting sleeve or hair with one hand, weight shifted onto one hip, looking off-camera",
    "wide shot with subject small in the environment against an open architectural background, atmospheric depth and bokeh",
    "intimate close-up lying back on a bed or sofa with hair spread naturally, looking toward camera",
    "candid mid-laugh reaction turning slightly away from camera, hand brushing a loose strand of hair back",
];

pub const VIDEO_COMPOSITION_RULES: [&str; 9] = [
    "STRICT COMPOSITION: rule-of-thirds composition, the subject positioned on the left vertical third of the frame, facing and moving toward the right into open lead room on the right two-thirds, steady camera",
    "STRICT COMPOSITION: rule-of-thirds composition, the subject positioned on the right vertical third of the frame, facing and moving toward the left into open lead room on the left two-thirds, steady camera",
    "STRICT COMPOSITION: golden ratio phi-grid composition, the focal point placed near the lower-right golden intersection (about 62% from the left, 62% from the top), open space in the upper-left, steady camera",
    "STRICT COMPOSITION: golden ratio composition, the face and eyes placed near the upper-left golden intersection (about 38% from the left, 38% from the top), looking toward open space on the right, steady camera",
    "STRICT COMPOSITION: high-angle shot looking down from a 30-degree tilt, the subject placed on the lower-left third with the environment filling the right two-thirds, steady camera",
    "STRICT COMPOSITION: low-angle shot from knee or hip height looking slightly up, the subject placed on the left third with vertical lines filling the right third, steady camera",
    "STRICT COMPOSITION: leading lines from architecture or landscape converging toward the subject on the right third, gaze directed toward the left along the lines, steady camera",
    "STRICT COMPOSITION: generous negative space composition, the subject occupying the left third with atmospheric bokeh filling the right two-thirds, steady camera",
    "STRICT COMPOSITION: layered depth composition with a softly blurred foreground element on the right third, the subject sharp on the left third looking into open space, steady camera",
];

pub const VIDEO_COMPOSITION_LABELS: [&str; 9] = [
    "Правило третей: объект слева, взгляд/движение вправо",
    "Правило третей: объект справа, взгляд/движение влево",
    "Золотое сечение: нижний правый узел (62% / 62%)",
    "Золотое сечение: верхний левый узел (38% / 38%)",
    "Ракурс сверху вниз (30°), объект на нижней левой трети",
    "Ракурс снизу вверх, объект на левой трети",
    "Ведущие линии к объекту на правой трети",
    "Негативное пространство: объект на левой трети",
    "Слоистая глубина: размытый передний план справа",
];

pub const MUSIC_KEYS: [&str; 15] = [
    "C major", "G major", "D major", "A major", "E major", "F major", "F# major", "Bb major",
    "A minor", "E minor", "D minor", "B minor", "F# minor", "C minor", "G minor",
];

pub const CENTERED_REGEX_PATTERN: &str = "\\b(subject\\s+centered|centered\\s+subject|centered\\s+in\\s+the\\s+(?:frame|middle)|centered\\s+composition)\\b";

pub const OMNI_GGUF: &str = "qwen-image-2.1-step90000-Q5_K_M.gguf";

pub const LEGACY_GGUF: &str = "qwen-image-2.1-UC-Q4_K_M.gguf";

pub const TURBO_LORA: &str = "chatrlabs-omni-turbo-8step-fp32.safetensors";

pub const QWEN_CLIP: &str = "qwen3vl_8b_int8_convrot.safetensors";

pub const QWEN_VAE: &str = "qwen_image_2.1_vae_bf16.safetensors";

pub const SHOT_POSE_HEAD: &str = "SHOT POSE AND ACTION (highest priority — overrides any default pose, hand placement or standing posture in the general description): ";

pub const SHOT_CONTEXT_SEP: &str = "\n\nCharacter and scene context (ignore any default pose or hand placement from this context if a shot pose is given above):\n";

pub const ANCHOR_IDENTITY_PREFIX: &str = "Take ONLY the woman's identity (face, hair, body proportions), outfit and overall photographic color style from the reference image. Do NOT copy the reference pose, camera angle or composition — create a clearly different pose, framing and background as described below.\n";

pub const EDIT_STYLE_ANCHOR_PREFIX: &str = "Keep the same edited style and color grading as the additional reference image, while following the new edit instruction (change pose, framing or background if requested).\n";
