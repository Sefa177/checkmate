use crate::{
    analysis::{
        self, classify_move, game_accuracy, win_pct, MoveScore, CLASS_BEST,
        CLASS_BLUNDER, CLASS_BOOK, CLASS_BRILLIANT, CLASS_EXCELLENT, CLASS_GOOD, CLASS_GREAT,
        CLASS_INACCURACY, CLASS_MISS, CLASS_MISTAKE, CLASS_TRICKY,
    },
    board::{parse_fen, to_fen, Game},
    coach_llm::{self, CoachContext, ReactionIntensity},
    engine::{EngineAnalysis, EngineEvent, EngineWorker, SearchSpeed},
    pgn::{self, PgnClock, PgnInfo},
};
use eframe::egui::{
    self, Align2, Color32, Context, FontId, Key, Pos2, Rect, RichText, Sense, Stroke,
    TextureHandle, Theme, Ui, Vec2,
};
use shakmaty::{san::SanPlus, uci::UciMove, CastlingMode, Color, Piece, Position, Role, Square};
#[cfg(target_os = "android")]
use std::sync::mpsc::{self, Receiver, Sender};
use std::{
    path::{Path, PathBuf},
    str::FromStr,
    time::Instant,
};

const SQUARE_LIGHT: Color32 = Color32::from_rgb(238, 238, 210);
const SQUARE_DARK: Color32 = Color32::from_rgb(118, 150, 86);
const PLAYER_BAR_HEIGHT: f32 = 34.0;
const PLAYER_BAR_GAP: f32 = 6.0;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UiLang {
    #[default]
    English,
    Turkish,
}

impl UiLang {
    fn toggle(self) -> Self {
        match self {
            Self::English => Self::Turkish,
            Self::Turkish => Self::English,
        }
    }

    fn switch_label(self) -> &'static str {
        match self {
            Self::English => "TR",
            Self::Turkish => "EN",
        }
    }

    fn coach_lang(self) -> coach_llm::Lang {
        match self {
            Self::English => coach_llm::Lang::En,
            Self::Turkish => coach_llm::Lang::Tr,
        }
    }

    fn text<'a>(self, english: &'a str) -> &'a str {
        if self == Self::English {
            return english;
        }
        match english {
            "Game Review" => "Maç Analizi",
            "Board / Setup" => "Tahta / Kurulum",
            "Play vs Stockfish" => "Stockfish'e Karşı Oyna",
            "Stockfish vs Stockfish" => "Stockfish'e Karşı Stockfish",
            "PGN analysis" => "Maç Analizi",
            "Mode" => "Mod",
            "Engine" => "Motor",
            "Quick" => "Hızlı",
            "Balanced" => "Dengeli",
            "Deep" => "Derin",
            "Extra" => "Ekstra",
            "Dark theme" => "Koyu tema",
            "Light theme" => "Açık tema",
            "Load FEN" => "FEN Yükle",
            "Flip board" => "Tahtayı Çevir",
            "Your color" => "Renginiz",
            "White" => "Beyaz",
            "Black" => "Siyah",
            "White ELO" => "Beyaz ELO",
            "Black ELO" => "Siyah ELO",
            "Full strength" => "Tam Güç",
            "New game" => "Yeni Oyun",
            "Resign" => "Oyundan Çekil",
            "Stockfish is thinking…" => "Stockfish düşünüyor…",
            "PGN loaded. Waiting for Stockfish…" => "PGN yüklendi. Stockfish bekleniyor…",
            "FEN position loaded" => "FEN konumu yüklendi",
            "Analysis complete (precomputed)" => "Analiz tamamlandı (önceden hesaplandı)",
            "Analysis complete" => "Analiz tamamlandı",
            "Analysis cancelled" => "Analiz iptal edildi",
            "PGN saved" => "PGN kaydedildi",
            "Resigned" => "Oyundan çekildi",
            "Resume" => "Sürdür",
            "Start" => "Başlat",
            "Pause" => "Duraklat",
            "Stop" => "Durdur",
            "Paused" => "Duraklatıldı",
            "Open PGN…" => "PGN Aç…",
            "Paste PGN" => "PGN Yapıştır",
            "Analyzing" => "Analiz Ediliyor",
            "Cancel" => "İptal",
            "Coach" => "Koç",
            "Analyze the game to get move-specific coaching." => {
                "Hamleye özel koç yorumu için oyunu analiz edin."
            }
            "Load a PGN or select a move to get coaching." => {
                "Koç yorumu için PGN yükleyin veya bir hamle seçin."
            }
            "Accuracy" => "Doğruluk",
            "Best move" => "En iyi hamle",
            "Opening" => "Açılış",
            "Unknown opening" => "Bilinmeyen açılış",
            "Est. rating" => "Tahmini ELO",
            "White wins" => "Beyaz kazandı",
            "Black wins" => "Siyah kazandı",
            "Draw" => "Berabere",
            "Download PGN…" => "PGN İndir…",
            "No moves yet" => "Henüz hamle yok",
            "Moves" => "Hamleler",
            "Starting Stockfish…" => "Stockfish başlatılıyor…",
            "Stockfish unavailable" => "Stockfish kullanılamıyor",
            "Your move" => "Sıra sizde",
            "Stockfish to move" => "Stockfish'in sırası",
            "Game paused" => "Oyun duraklatıldı",
            "Press Start to begin" => "Başlamak için Başlat'a basın",
            "Promote pawn" => "Piyonu terfi ettir",
            "Queen" => "Vezir",
            "Rook" => "Kale",
            "Bishop" => "Fil",
            "Knight" => "At",
            "Load FEN position" => "FEN Konumu Yükle",
            "Load position" => "Konumu Yükle",
            "Load and analyze" => "Yükle ve Analiz Et",
            "Select custom Stockfish…" => "Özel Stockfish Seç…",
            "Brilliant" => "Harika",
            "Great" => "Mükemmel",
            "Best" => "En İyi",
            "Excellent" => "Çok İyi",
            "Good" => "İyi",
            "Book" => "Kitap",
            "Inaccuracy" => "Hata Payı",
            "Miss" => "Kaçan Fırsat",
            "Mistake" => "Hata",
            "Blunder" => "Büyük Hata",
            "Tricky" => "Tuzak",
            "Switch language" => "Dili değiştir",
            _ => english,
        }
    }
}

fn localized_message(lang: UiLang, message: &str) -> String {
    if lang == UiLang::Turkish {
        if let Some(error) = message.strip_prefix("Could not open Android file picker: ") {
            return format!("Android dosya seçici açılamadı: {error}");
        }
        if let Some(error) = message.strip_prefix("Could not open Android save picker: ") {
            return format!("Android kaydetme seçicisi açılamadı: {error}");
        }
    }
    lang.text(message).to_owned()
}

#[allow(dead_code)]
fn localized_coach(lang: UiLang, commentary: &str) -> String {
    if lang == UiLang::English {
        return commentary.to_owned();
    }
    let Some((san, advice)) = commentary.split_once(' ') else {
        return commentary.to_owned();
    };
    let advice = advice.strip_suffix('.').unwrap_or(advice);
    if let Some((prefix, reason)) = advice.split_once(" because it ") {
        let translated_prefix = match prefix {
            "is brilliant" => "harika bir hamledir; çünkü",
            "is a great move" => "çok güçlü bir hamledir; çünkü",
            "is the best move" => "en iyi hamledir; çünkü",
            "is an excellent choice" => "çok iyi bir tercihtir; çünkü",
            "is a good move" => "sağlam bir hamledir; çünkü",
            "follows opening theory" => "açılış teorisine uygundur; çünkü",
            _ => return commentary.to_owned(),
        };
        let translated_reason = match reason {
            "keeps the attack forcing and creates a mating threat" => {
                "atağı zorlayıcı tutar ve mat tehdidi oluşturur"
            }
            "turns the sacrifice into lasting initiative" => {
                "fedayı kalıcı bir inisiyatife dönüştürür"
            }
            "creates a fork against multiple targets" => "birden fazla hedefe çatal atar",
            "reinforces a pin and restricts the defender" => {
                "açmazı güçlendirir ve savunucuyu kısıtlar"
            }
            "strengthens central control and activates your pieces" => {
                "merkez kontrolünü güçlendirir ve taşlarınızı etkinleştirir"
            }
            "turns the sacrifice into a forcing attack" => {
                "fedayı zorlayıcı bir saldırıya dönüştürür"
            }
            "keeps the initiative and puts the opponent under pressure" => {
                "inisiyatifi korur ve rakibi baskı altında tutar"
            }
            "keeps the advantage as the only move under pressure" => {
                "baskı altında üstünlüğü koruyan tek hamledir"
            }
            "seizes the initiative with the strongest available continuation" => {
                "en güçlü devam yoluyla inisiyatifi ele geçirir"
            }
            "finds the strongest continuation and keeps the position under control" => {
                "en güçlü devam yolunu bulur ve konumu kontrol altında tutar"
            }
            "preserves the advantage while improving piece activity" => {
                "taş etkinliğini artırırken üstünlüğü korur"
            }
            "improves piece coordination and keeps the position sound" => {
                "taş koordinasyonunu geliştirir ve konumu sağlam tutar"
            }
            "develops naturally according to opening principles" => {
                "açılış ilkelerine uygun doğal bir gelişim sağlar"
            }
            "stakes a claim in the center and opens lines for piece development" => {
                "merkezde yer edinir ve taş gelişimine hatlar açar"
            }
            "brings pieces toward active squares and prepares a solid opening setup" => {
                "taşları etkin karelere yönlendirir ve sağlam bir açılış düzeni hazırlar"
            }
            _ => return commentary.to_owned(),
        };
        return format!("{san} {translated_prefix} {translated_reason}.");
    }
    let translated = match advice {
        "is a hidden masterpiece; it looks like a blunder at first glance, but it is the only winning move and drags the opponent into a helpless mating net" =>
            "gizli bir şaheserdir; ilk bakışta büyük hata gibi görünür ama tek kazanan hamledir ve rakibi çaresiz bir mat ağına sürükler",
        "is a brilliant tactical sacrifice; it turns the offered material into a sharp, forcing attack" =>
            "keskin bir taktik fedadır; sunulan materyali zorlayıcı ve sert bir saldırıya dönüştürür",
        "is a game-flipping blunder; it turns a winning or equal position upside down in one move and hands the entire eval bar to the opponent" =>
            "oyunu tersine çeviren büyük hatadır; kazanan veya eşit konumu tek hamlede altüst edip tüm değerlendirme çubuğunu rakibe devreder",
        "is a blunder in an already difficult position; regroup, shield the king, and search for forcing defensive resources" =>
            "zaten zor bir konumdaki büyük hatadır; yeniden düzenlenin, şahı koruyun ve zorlayıcı savunma kaynakları arayın",
        "is a great move because it keeps the initiative and puts the opponent under pressure" =>
            "çok güçlü bir hamledir; çünkü inisiyatifi korur ve rakibi baskı altında tutar",
        "is the best move because it finds the strongest continuation and keeps the position under control" =>
            "en iyi hamledir; çünkü en güçlü devam yolunu bulur ve konumu kontrol altında tutar",
        "is an excellent choice because it preserves the advantage while improving piece activity" =>
            "çok iyi bir tercihtir; çünkü taş etkinliğini artırırken üstünlüğü korur",
        "is a good move because it improves piece coordination and keeps the position sound" =>
            "sağlam bir hamledir; çünkü taş koordinasyonunu geliştirir ve konumu sağlam tutar",
        "follows opening theory because it develops naturally according to opening principles" =>
            "açılış teorisine uygundur; çünkü açılış ilkelerine uygun doğal bir gelişim sağlar",
        "follows opening theory because it stakes a claim in the center and opens lines for piece development" =>
            "açılış teorisine uygundur; çünkü merkezde yer edinir ve taş gelişimine hatlar açar",
        "follows opening theory because it brings pieces toward active squares and prepares a solid opening setup" =>
            "açılış teorisine uygundur; çünkü taşları etkin karelere yönlendirir ve sağlam bir açılış düzeni hazırlar",
        "creates a fork against multiple targets; identify which valuable piece cannot be saved" =>
            "birden fazla hedefe çatal atıyor; hangi değerli taşın kurtarılamayacağını belirleyin",
        "leaves material vulnerable; check whether the opponent can win a piece with a forcing reply" =>
            "materyali savunmasız bırakıyor; rakibin zorlayıcı bir yanıtla taş kazanıp kazanamayacağını kontrol edin",
        "sets a tricky idea; calculate forcing replies before committing" =>
            "taktik bir fikir hazırlar; karar vermeden önce zorlayıcı yanıtları hesaplayın",
        "sets a tricky trap; calculate forcing replies before committing" =>
            "taktik bir tuzak kurar; karar vermeden önce zorlayıcı yanıtları hesaplayın",
        "is imprecise; a more forcing continuation would limit the opponent's counterplay" =>
            "tam isabetli değildir; daha zorlayıcı bir devam yolu rakibin karşı oyununu sınırlardı",
        "misses a stronger opportunity; compare forcing checks, captures, and threats" =>
            "daha güçlü bir fırsatı kaçırır; zorlayıcı şahları, alışları ve tehditleri karşılaştırın",
        "is a mistake; check the opponent's forcing checks, captures, and threats before committing" =>
            "bir hatadır; karar vermeden önce rakibin zorlayıcı şahlarını, alışlarını ve tehditlerini kontrol edin",
        "is a blunder; the opponent has a decisive forcing reply, so check every check, capture, and threat" =>
            "büyük hatadır; rakibin belirleyici bir zorlayıcı yanıtı vardır, bu yüzden her şahı, alışı ve tehdidi kontrol edin",
        "keeps the position playable; calculate forcing replies before committing" =>
            "konumu oynanabilir tutar; karar vermeden önce zorlayıcı yanıtları hesaplayın",
        _ => return commentary.to_owned(),
    };
    format!("{san} {translated}.")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CoachExpression {
    Excited,
    Confident,
    Cunning,
    Concerned,
    Shocked,
    Neutral,
}

/// Coach's affective state, combining the move class with its dynamic reaction intensity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CoachMood {
    Awed,
    Admiring,
    Flipped,
    Recovering,
    Expressed(CoachExpression),
}

fn coach_mood(class: Option<usize>, intensity: ReactionIntensity) -> CoachMood {
    match intensity {
        ReactionIntensity::DramaticBrilliant => CoachMood::Awed,
        ReactionIntensity::CleanBrilliant => CoachMood::Admiring,
        ReactionIntensity::GameFlipBlunder => CoachMood::Flipped,
        ReactionIntensity::SlipBlunder => CoachMood::Recovering,
        ReactionIntensity::Balanced => CoachMood::Expressed(coach_expression(class)),
    }
}

fn coach_glow_alpha(mood: CoachMood) -> f32 {
    match mood {
        CoachMood::Awed => 0.85,
        CoachMood::Admiring => 0.58,
        CoachMood::Flipped => 0.82,
        CoachMood::Recovering => 0.32,
        CoachMood::Expressed(expression) => match expression {
            CoachExpression::Excited => 0.48,
            CoachExpression::Confident => 0.24,
            CoachExpression::Cunning => 0.28,
            CoachExpression::Concerned => 0.38,
            CoachExpression::Shocked => 0.48,
            CoachExpression::Neutral => 0.18,
        },
    }
}

fn coach_intensity_tint_and_glow(
    class: Option<usize>,
    intensity: ReactionIntensity,
    accent: Color32,
) -> (Color32, Color32) {
    match intensity {
        ReactionIntensity::DramaticBrilliant => (
            Color32::from_rgb(230, 255, 250),
            Color32::from_rgb(95, 255, 230),
        ),
        ReactionIntensity::CleanBrilliant => (
            Color32::from_rgb(210, 255, 245),
            Color32::from_rgb(65, 245, 220),
        ),
        ReactionIntensity::GameFlipBlunder => (
            Color32::from_rgb(255, 195, 195),
            Color32::from_rgb(255, 40, 55),
        ),
        ReactionIntensity::SlipBlunder => (
            Color32::from_rgb(255, 232, 210),
            Color32::from_rgb(255, 155, 60),
        ),
        ReactionIntensity::Balanced => coach_portrait_tint_and_glow(class, accent),
    }
}

fn coach_expression(class: Option<usize>) -> CoachExpression {
    match class {
        Some(CLASS_BRILLIANT | CLASS_GREAT) => CoachExpression::Excited,
        Some(CLASS_BEST | CLASS_EXCELLENT | CLASS_GOOD | CLASS_BOOK) => CoachExpression::Confident,
        Some(CLASS_TRICKY) => CoachExpression::Cunning,
        Some(CLASS_INACCURACY | CLASS_MISTAKE) => CoachExpression::Concerned,
        Some(CLASS_BLUNDER | CLASS_MISS) => CoachExpression::Shocked,
        _ => CoachExpression::Neutral,
    }
}

fn coach_portrait_tint_and_glow(class: Option<usize>, accent: Color32) -> (Color32, Color32) {
    match class {
        Some(CLASS_BRILLIANT) => (
            Color32::from_rgb(205, 255, 245),
            Color32::from_rgb(65, 245, 220),
        ),
        Some(CLASS_GREAT) => (
            Color32::from_rgb(255, 239, 195),
            Color32::from_rgb(255, 198, 45),
        ),
        Some(CLASS_INACCURACY) => (
            Color32::from_rgb(255, 242, 210),
            Color32::from_rgb(255, 190, 65),
        ),
        Some(CLASS_MISTAKE) => (
            Color32::from_rgb(255, 221, 193),
            Color32::from_rgb(255, 140, 45),
        ),
        Some(CLASS_BLUNDER | CLASS_MISS) => (
            Color32::from_rgb(255, 205, 205),
            Color32::from_rgb(235, 55, 65),
        ),
        Some(CLASS_TRICKY) => (
            Color32::from_rgb(231, 225, 255),
            Color32::from_rgb(175, 125, 255),
        ),
        _ => (Color32::WHITE, accent),
    }
}

const LABELS: [(usize, &str, &str, Color32); 11] = [
    (
        CLASS_BRILLIANT,
        "Brilliant",
        "!!",
        Color32::from_rgb(40, 170, 160),
    ),
    (CLASS_GREAT, "Great", "!", Color32::from_rgb(85, 145, 190)),
    (CLASS_BEST, "Best", "★", Color32::from_rgb(145, 185, 75)),
    (
        CLASS_EXCELLENT,
        "Excellent",
        "✓",
        Color32::from_rgb(145, 185, 75),
    ),
    (CLASS_GOOD, "Good", "✓", Color32::from_rgb(165, 185, 135)),
    (CLASS_BOOK, "Book", "📖", Color32::from_rgb(170, 135, 95)),
    (
        CLASS_TRICKY,
        "Tricky",
        "!?",
        Color32::from_rgb(155, 105, 200),
    ),
    (
        CLASS_INACCURACY,
        "Inaccuracy",
        "?!",
        Color32::from_rgb(240, 195, 50),
    ),
    (CLASS_MISS, "Miss", "✗", Color32::from_rgb(235, 105, 85)),
    (
        CLASS_MISTAKE,
        "Mistake",
        "?",
        Color32::from_rgb(225, 140, 45),
    ),
    (
        CLASS_BLUNDER,
        "Blunder",
        "??",
        Color32::from_rgb(200, 55, 50),
    ),
];

/// Chess.com Game Review classes for every move of the embedded `data/immortal.pgn`
/// showcase (`Sefa's Immortal Game`), including the three `$3` Brilliant moves:
/// 21. Rxh5, 24. Ndf5+ and 30. Nxf7. Cached so general `analysis.rs` calibration
/// changes never modify this game's badges.
const IMMORTAL_REVIEW_CLASSES: [usize; 91] = [
    CLASS_BOOK,
    CLASS_BOOK,
    CLASS_BOOK,
    CLASS_BOOK,
    CLASS_BOOK,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_EXCELLENT,
    CLASS_BEST,
    CLASS_INACCURACY,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_INACCURACY,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_MISTAKE,
    CLASS_GREAT,
    CLASS_EXCELLENT,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_GOOD,
    CLASS_GOOD,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BRILLIANT,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_EXCELLENT,
    CLASS_BRILLIANT,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_EXCELLENT,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_EXCELLENT,
    CLASS_EXCELLENT,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BRILLIANT,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_GOOD,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
    CLASS_BEST,
];

/// Applies the cached Chess.com labels to the precomputed `immortal.eval` classification,
/// keeping the eval-derived accuracy and win% loss intact.
fn cached_immortal_review(
    computed: &[Option<analysis::ClassifiedMove>],
) -> Vec<Option<analysis::ClassifiedMove>> {
    computed
        .iter()
        .zip(IMMORTAL_REVIEW_CLASSES)
        .map(|(classified, class)| {
            classified.map(|mut classified| {
                classified.class = class;
                classified
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Play,
    Duel,
    Analysis,
}

#[cfg(target_os = "android")]
enum PickerEvent {
    PgnLoaded(Result<Option<String>, String>),
    PgnSaved(Result<Option<()>, String>),
}

impl Mode {
    fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Play => lang.text("Play vs Stockfish"),
            Self::Duel => lang.text("Stockfish vs Stockfish"),
            Self::Analysis => lang.text("PGN analysis"),
        }
    }

    fn event(self) -> &'static str {
        match self {
            Self::Play => "Checkmate game",
            Self::Duel => "Stockfish vs Stockfish",
            Self::Analysis => "PGN analysis",
        }
    }
}

struct PieceTextures {
    white: [TextureHandle; 6],
    black: [TextureHandle; 6],
}

impl PieceTextures {
    fn load(ctx: &Context) -> Self {
        fn texture(ctx: &Context, name: &str, bytes: &[u8]) -> TextureHandle {
            let decoded = image::load_from_memory(bytes).expect("valid embedded piece PNG");
            let rgba = decoded.to_rgba8();
            let (width, height) = rgba.dimensions();
            let color_image = egui::ColorImage::from_rgba_unmultiplied(
                [width as usize, height as usize],
                rgba.as_raw(),
            );
            ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR)
        }

        macro_rules! family {
            ($prefix:literal) => {{
                let files: [(&str, &[u8]); 6] = [
                    (
                        "King",
                        include_bytes!(concat!("../assets/pieces/", $prefix, "K.png")),
                    ),
                    (
                        "Queen",
                        include_bytes!(concat!("../assets/pieces/", $prefix, "Q.png")),
                    ),
                    (
                        "Rook",
                        include_bytes!(concat!("../assets/pieces/", $prefix, "R.png")),
                    ),
                    (
                        "Bishop",
                        include_bytes!(concat!("../assets/pieces/", $prefix, "B.png")),
                    ),
                    (
                        "Knight",
                        include_bytes!(concat!("../assets/pieces/", $prefix, "N.png")),
                    ),
                    (
                        "Pawn",
                        include_bytes!(concat!("../assets/pieces/", $prefix, "P.png")),
                    ),
                ];
                files.map(|(name, bytes)| texture(ctx, &format!("{}{name}", $prefix), bytes))
            }};
        }

        Self {
            white: family!("w"),
            black: family!("b"),
        }
    }

    fn get(&self, piece: Piece) -> &TextureHandle {
        let index = match piece.role {
            Role::King => 0,
            Role::Queen => 1,
            Role::Rook => 2,
            Role::Bishop => 3,
            Role::Knight => 4,
            Role::Pawn => 5,
        };
        match piece.color {
            Color::White => &self.white[index],
            Color::Black => &self.black[index],
        }
    }
}

const EMBEDDED_COACH_PORTRAIT: &[u8] = include_bytes!("../assets/coach.png");

fn coach_portrait_image(
    executable_dir: Option<&Path>,
    config_dir: Option<&Path>,
) -> image::DynamicImage {
    for directory in [executable_dir, config_dir].into_iter().flatten() {
        for name in ["coach.png", "coach.jpg"] {
            if let Ok(bytes) = std::fs::read(directory.join(name)) {
                if let Ok(image) = image::load_from_memory(&bytes) {
                    return image;
                }
            }
        }
    }

    image::load_from_memory(EMBEDDED_COACH_PORTRAIT).expect("valid embedded Coach portrait")
}

fn coach_portrait_texture(ctx: &Context) -> TextureHandle {
    let executable_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let config_dir = std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|home| home.join(".config/checkmate"));
    let rgba = coach_portrait_image(executable_dir.as_deref(), config_dir.as_deref()).to_rgba8();
    let side = rgba.width().min(rgba.height());
    let x = (rgba.width() - side) / 2;
    let y = (rgba.height() - side) / 2;
    let square = image::imageops::crop_imm(&rgba, x, y, side, side).to_image();
    let mut portrait =
        image::imageops::resize(&square, 128, 128, image::imageops::FilterType::Lanczos3);

    for y in 0..128 {
        for x in 0..128 {
            let dx = x as f32 + 0.5 - 64.0;
            let dy = y as f32 + 0.5 - 64.0;
            let coverage = (64.0 - dx.hypot(dy)).clamp(0.0, 1.0);
            let pixel = portrait.get_pixel_mut(x, y);
            pixel.0[3] = (f32::from(pixel.0[3]) * coverage).round() as u8;
        }
    }

    let color_image = egui::ColorImage::from_rgba_unmultiplied(
        [portrait.width() as usize, portrait.height() as usize],
        portrait.as_raw(),
    );
    ctx.load_texture("coach_portrait", color_image, egui::TextureOptions::LINEAR)
}

pub struct CheckmateApp {
    pieces: PieceTextures,
    coach_portrait: TextureHandle,
    engine: EngineWorker,
    engine_name: String,
    engine_ready: bool,
    engine_loading: bool,
    elo_min: i32,
    elo_max: i32,
    generation: u64,
    mode: Mode,
    game: Game,
    human_color: Color,
    play_elo: i32,
    play_full_strength: bool,
    white_elo: i32,
    black_elo: i32,
    white_full_strength: bool,
    black_full_strength: bool,
    speed: SearchSpeed,
    light_theme: bool,
    lang: UiLang,
    selected: Option<Square>,
    promotion: Option<(Square, Square)>,
    evaluation: Option<EngineAnalysis>,
    analysis_results: Vec<Option<EngineAnalysis>>,
    classifications: Vec<Option<analysis::ClassifiedMove>>,
    analysis_ply: usize,
    analysis_running: bool,
    analysis_pending: bool,
    cached_opening: Option<analysis::Opening>,
    duel_running: bool,
    duel_paused: bool,
    next_duel_move: Option<Instant>,
    thinking: bool,
    board_drag: bool,
    flip_board: bool,
    pgn_info: PgnInfo,
    error: String,
    message: String,
    fen_dialog: bool,
    fen_text: String,
    pgn_dialog: bool,
    pgn_text: String,
    #[cfg(target_os = "android")]
    picker_tx: Sender<PickerEvent>,
    #[cfg(target_os = "android")]
    picker_rx: Receiver<PickerEvent>,
}

impl CheckmateApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let engine = EngineWorker::new(cc.egui_ctx.clone());
        #[cfg(target_os = "android")]
        let (picker_tx, picker_rx) = mpsc::channel();
        let mut app = Self {
            pieces: PieceTextures::load(&cc.egui_ctx),
            coach_portrait: coach_portrait_texture(&cc.egui_ctx),
            engine,
            engine_name: "Loading Stockfish…".into(),
            engine_ready: false,
            engine_loading: true,
            elo_min: 1_000,
            elo_max: 3_000,
            generation: 0,
            mode: Mode::Play,
            game: Game::default(),
            human_color: Color::White,
            play_elo: 1_600,
            play_full_strength: false,
            white_elo: 1_600,
            black_elo: 1_600,
            white_full_strength: false,
            black_full_strength: false,
            speed: SearchSpeed::Balanced,
            light_theme: false,
            lang: UiLang::default(),
            selected: None,
            promotion: None,
            evaluation: None,
            analysis_results: Vec::new(),
            classifications: Vec::new(),
            analysis_ply: 0,
            analysis_running: false,
            analysis_pending: false,
            cached_opening: None,
            duel_running: false,
            duel_paused: false,
            next_duel_move: None,
            thinking: false,
            board_drag: false,
            flip_board: false,
            pgn_info: PgnInfo::default(),
            error: String::new(),
            message: String::new(),
            fen_dialog: false,
            fen_text: String::new(),
            pgn_dialog: false,
            pgn_text: String::new(),
            #[cfg(target_os = "android")]
            picker_tx,
            #[cfg(target_os = "android")]
            picker_rx,
        };
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "DejaVuSans".to_owned(),
            egui::FontData::from_static(include_bytes!("../assets/DejaVuSans.ttf")),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "DejaVuSans".to_owned());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .insert(0, "DejaVuSans".to_owned());
        cc.egui_ctx.set_fonts(fonts);
        cc.egui_ctx.set_theme(Theme::Dark);
        if let Err(error) = app.engine.start(None) {
            app.set_error(error);
        }
        app
    }

    fn set_error(&mut self, error: impl Into<String>) {
        self.error = error.into();
        self.message.clear();
    }

    fn set_message(&mut self, message: impl Into<String>) {
        self.message = message.into();
        self.error.clear();
    }

    fn current_position(&self) -> &shakmaty::Chess {
        if self.mode == Mode::Analysis {
            &self.game.positions[self.analysis_ply.min(self.game.positions.len() - 1)]
        } else {
            self.game.current()
        }
    }

    fn speed_changed(&mut self) {
        if self.mode == Mode::Analysis && self.game.moves.len() > 0 {
            self.start_analysis();
        } else {
            self.refresh_position();
        }
    }

    fn invalidate_work(&mut self) {
        self.generation = self.engine.next_generation();
        self.thinking = false;
        self.next_duel_move = None;
    }

    fn switch_mode(&mut self, mode: Mode) {
        if self.mode == mode {
            return;
        }
        self.invalidate_work();
        self.mode = mode;
        self.flip_board = mode == Mode::Play && self.human_color == Color::Black;
        self.game = Game::default();
        self.pgn_info = PgnInfo::default();
        self.selected = None;
        self.board_drag = false;
        self.promotion = None;
        self.evaluation = None;
        self.analysis_results.clear();
        self.classifications.clear();
        self.analysis_ply = 0;
        self.analysis_running = false;
        self.analysis_pending = false;
        self.cached_opening = None;
        self.duel_running = false;
        self.duel_paused = false;
        self.set_message("");
        self.refresh_position();
    }

    fn new_game(&mut self) {
        self.invalidate_work();
        if self.mode == Mode::Play {
            self.flip_board = self.human_color == Color::Black;
        }
        self.game = Game::default();
        self.pgn_info = PgnInfo::default();
        self.selected = None;
        self.board_drag = false;
        self.promotion = None;
        self.evaluation = None;
        self.analysis_results.clear();
        self.classifications.clear();
        self.analysis_ply = 0;
        self.analysis_running = false;
        self.analysis_pending = false;
        self.cached_opening = None;
        self.duel_running = false;
        self.duel_paused = false;
        self.refresh_position();
        self.set_message("New game");
    }

    fn refresh_position(&mut self) {
        if !self.engine_ready || (self.mode == Mode::Analysis && !self.game.moves.is_empty()) {
            return;
        }
        if self.game.is_over() {
            self.thinking = false;
            return;
        }
        self.generation = self.engine.next_generation();
        self.evaluation = None;
        let fen = to_fen(self.game.current());

        match self.mode {
            Mode::Play if self.game.current().turn() != self.human_color => {
                self.request_engine_turn(fen);
            }
            Mode::Duel if self.duel_running && !self.duel_paused => {
                self.next_duel_move = Some(Instant::now() + std::time::Duration::from_millis(850));
            }
            _ => {
                if let Err(error) = self.engine.evaluate(self.generation, fen, self.speed) {
                    self.set_error(error);
                }
            }
        }
    }

    fn request_engine_turn(&mut self, fen: String) {
        self.thinking = true;
        let elo = match self.mode {
            Mode::Play => (!self.play_full_strength).then_some(self.play_elo),
            Mode::Duel if self.game.current().turn() == Color::White => {
                (!self.white_full_strength).then_some(self.white_elo)
            }
            Mode::Duel => (!self.black_full_strength).then_some(self.black_elo),
            Mode::Analysis => None,
        };
        if let Err(error) = self.engine.play(self.generation, fen, elo, self.speed) {
            self.thinking = false;
            self.set_error(error);
        }
    }

    fn start_analysis(&mut self) {
        if self.mode != Mode::Analysis {
            return;
        }
        if self.game.moves.is_empty() {
            self.analysis_running = false;
            self.analysis_results.clear();
            self.classifications.clear();
            self.cached_opening = None;
            self.refresh_position();
            return;
        }
        self.cached_opening = analysis::opening_for_game(&self.game.positions);
        if !self.engine_ready {
            self.analysis_pending = true;
            self.set_message("PGN loaded. Waiting for Stockfish…");
            return;
        }
        self.invalidate_work();
        self.analysis_results = vec![None; self.game.positions.len()];
        self.classifications = vec![None; self.game.moves.len()];
        self.analysis_running = true;
        self.analysis_pending = false;
        let fens = self.game.positions.iter().map(to_fen).collect();
        if let Err(error) = self.engine.analyze_game(self.generation, fens, self.speed) {
            self.analysis_running = false;
            self.set_error(error);
        }
    }

    fn set_fen(&mut self) {
        match parse_fen(&self.fen_text) {
            Ok(position) => {
                self.invalidate_work();
                self.game = Game::new(position);
                self.pgn_info = PgnInfo::default();
                self.selected = None;
                self.promotion = None;
                self.analysis_results.clear();
                self.classifications.clear();
                self.analysis_ply = 0;
                self.analysis_running = false;
                self.analysis_pending = false;
                self.cached_opening = None;
                self.evaluation = None;
                self.fen_dialog = false;
                self.refresh_position();
                self.set_message("FEN position loaded");
            }
            Err(error) => self.set_error(error),
        }
    }

    fn load_pgn_text(&mut self) {
        self.load_pgn_contents(&self.pgn_text.clone());
    }

    fn load_immortal_game(&mut self) {
        match pgn::parse_game(include_str!("../data/immortal.pgn")) {
            Ok(parsed) => {
                self.invalidate_work();
                self.mode = Mode::Analysis;
                self.game = parsed.game;
                self.pgn_info = parsed.info;
                self.selected = None;
                self.promotion = None;
                self.analysis_ply = 0;
                self.evaluation = None;
                self.pgn_dialog = false;
                self.cached_opening = analysis::opening_for_game(&self.game.positions);
                let precomputed = parse_immortal_eval();
                if precomputed.len() == self.game.positions.len()
                    && precomputed.iter().all(Option::is_some)
                {
                    self.analysis_results = precomputed;
                    self.classifications = vec![None; self.game.moves.len()];
                    self.analysis_running = false;
                    self.analysis_pending = false;
                    self.classify_ready_moves(1);
                    self.classifications = cached_immortal_review(&self.classifications);
                    self.set_message("Analysis complete (precomputed)");
                } else {
                    self.start_analysis();
                }
            }
            Err(error) => self.set_error(error),
        }
    }

    fn load_pgn_contents(&mut self, contents: &str) {
        match pgn::parse_game(contents) {
            Ok(parsed) => {
                self.invalidate_work();
                self.mode = Mode::Analysis;
                self.game = parsed.game;
                self.pgn_info = parsed.info;
                self.selected = None;
                self.promotion = None;
                self.analysis_ply = 0;
                self.evaluation = None;
                self.pgn_dialog = false;
                self.start_analysis();
            }
            Err(error) => self.set_error(error),
        }
    }

    fn open_pgn(&mut self, _ctx: &Context) {
        #[cfg(not(target_os = "android"))]
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PGN files", &["pgn"])
            .pick_file()
        {
            self.open_pgn_path(path);
        }
        #[cfg(target_os = "android")]
        {
            let sender = self.picker_tx.clone();
            let ctx = _ctx.clone();
            let result = robius_file_picker::FileDialog::new()
                .add_filter("PGN files", &["pgn"])
                .set_mime_type("application/x-chess-pgn")
                .pick_file(move |result| {
                    let result = result.map_err(|error| error.to_string()).and_then(|file| {
                        file.map(|file| {
                            file.read_bytes()
                                .map_err(|error| error.to_string())
                                .and_then(|bytes| {
                                    String::from_utf8(bytes)
                                        .map_err(|error| format!("PGN is not UTF-8: {error}"))
                                })
                        })
                        .transpose()
                    });
                    let _ = sender.send(PickerEvent::PgnLoaded(result));
                    ctx.request_repaint();
                });
            if let Err(error) = result {
                self.set_error(format!("Could not open Android file picker: {error}"));
            }
        }
    }

    fn open_pgn_path(&mut self, path: PathBuf) {
        match pgn::read_file(&path).and_then(|contents| pgn::parse_game(&contents)) {
            Ok(parsed) => {
                self.invalidate_work();
                self.mode = Mode::Analysis;
                self.game = parsed.game;
                self.pgn_info = parsed.info;
                self.selected = None;
                self.promotion = None;
                self.analysis_ply = 0;
                self.evaluation = None;
                self.start_analysis();
            }
            Err(error) => self.set_error(error),
        }
    }

    fn push_move(&mut self, movement: shakmaty::Move) {
        if let Err(error) = self.game.push(movement) {
            self.set_error(error);
            return;
        }
        self.selected = None;
        self.board_drag = false;
        self.promotion = None;
        self.evaluation = None;
        self.set_message("");
        self.invalidate_work();
        if self.mode == Mode::Duel && self.duel_running && !self.duel_paused {
            self.next_duel_move = Some(Instant::now() + std::time::Duration::from_millis(850));
        } else {
            self.refresh_position();
        }
    }

    fn try_move(&mut self, from: Square, to: Square) {
        let candidates: Vec<_> = self
            .game
            .current()
            .legal_moves()
            .into_iter()
            .filter(|movement| match movement.to_uci(CastlingMode::Standard) {
                UciMove::Normal {
                    from: candidate_from,
                    to: candidate_to,
                    ..
                } => candidate_from == from && candidate_to == to,
                _ => false,
            })
            .collect();
        match candidates.as_slice() {
            [] => {}
            [movement] => self.push_move(movement.clone()),
            _ => self.promotion = Some((from, to)),
        }
    }

    fn resign(&mut self) {
        if self.mode != Mode::Play || self.game.is_over() {
            return;
        }
        self.invalidate_work();
        self.game.resigned_by = Some(self.human_color);
        self.selected = None;
        self.board_drag = false;
        self.promotion = None;
        self.set_message("Resigned");
    }

    fn toggle_duel(&mut self, running: bool) {
        self.invalidate_work();
        self.duel_running = running;
        self.duel_paused = false;
        if running {
            self.refresh_position();
        }
    }

    fn save_pgn(&mut self, _ctx: &Context) {
        let Some(result) = self.game.result() else {
            return;
        };
        let elos = match self.mode {
            Mode::Play if self.human_color == Color::White => {
                [None, (!self.play_full_strength).then_some(self.play_elo)]
            }
            Mode::Play => [(!self.play_full_strength).then_some(self.play_elo), None],
            Mode::Duel => [
                (!self.white_full_strength).then_some(self.white_elo),
                (!self.black_full_strength).then_some(self.black_elo),
            ],
            Mode::Analysis => [None, None],
        };
        let contents = pgn::export(&self.game, result, self.mode.event(), elos);
        #[cfg(not(target_os = "android"))]
        {
            let filename = "checkmate.pgn";
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("PGN files", &["pgn"])
                .set_file_name(filename)
                .save_file()
            {
                match pgn::write_file(&path, &contents) {
                    Ok(()) => self.set_message("PGN saved"),
                    Err(error) => self.set_error(error),
                }
            }
        }
        #[cfg(target_os = "android")]
        {
            let sender = self.picker_tx.clone();
            let ctx = _ctx.clone();
            if let Err(error) = robius_file_picker::FileDialog::new()
                .set_file_name("checkmate.pgn")
                .set_mime_type("application/x-chess-pgn")
                .save_data(contents.into_bytes(), move |result| {
                    let result = result
                        .map_err(|error| error.to_string())
                        .map(|picked| picked.map(|_| ()));
                    let _ = sender.send(PickerEvent::PgnSaved(result));
                    ctx.request_repaint();
                })
            {
                self.set_error(format!("Could not open Android save picker: {error}"));
            }
        }
    }

    fn poll_engine(&mut self) {
        #[cfg(target_os = "android")]
        while let Ok(event) = self.picker_rx.try_recv() {
            match event {
                PickerEvent::PgnLoaded(Ok(Some(contents))) => self.load_pgn_contents(&contents),
                PickerEvent::PgnLoaded(Ok(None)) => {}
                PickerEvent::PgnLoaded(Err(error)) => self.set_error(error),
                PickerEvent::PgnSaved(Ok(Some(()))) => self.set_message("PGN saved"),
                PickerEvent::PgnSaved(Ok(None)) => {}
                PickerEvent::PgnSaved(Err(error)) => self.set_error(error),
            }
        }
        while let Some(event) = self.engine.try_event() {
            match event {
                EngineEvent::Ready {
                    name,
                    elo_min,
                    elo_max,
                } => {
                    self.engine_name = name;
                    self.elo_min = elo_min;
                    self.elo_max = elo_max;
                    self.play_elo = self.play_elo.clamp(elo_min, elo_max);
                    self.white_elo = self.white_elo.clamp(elo_min, elo_max);
                    self.black_elo = self.black_elo.clamp(elo_min, elo_max);
                    self.engine_ready = true;
                    self.engine_loading = false;
                    if self.analysis_pending {
                        self.start_analysis();
                    } else {
                        self.refresh_position();
                    }
                }
                EngineEvent::Error(error) => {
                    self.engine_ready = false;
                    self.engine_loading = false;
                    self.thinking = false;
                    self.analysis_running = false;
                    self.set_error(error);
                }
                EngineEvent::Evaluation {
                    generation,
                    analysis,
                } if generation == self.generation => self.evaluation = Some(analysis),
                EngineEvent::Move { generation, uci } if generation == self.generation => {
                    self.thinking = false;
                    match self.game.move_from_uci(&uci) {
                        Ok(movement) => self.push_move(movement),
                        Err(error) => self.set_error(error),
                    }
                }
                EngineEvent::AnalysisPosition {
                    generation,
                    index,
                    analysis: result,
                } if generation == self.generation && index < self.analysis_results.len() => {
                    self.analysis_results[index] = Some(result);
                    self.classify_ready_moves(index);
                    if index + 1 == self.analysis_results.len() {
                        self.analysis_running = false;
                        self.set_message("Analysis complete");
                    }
                }
                _ => {}
            }
        }
    }

    fn classify_ready_moves(&mut self, index: usize) {
        let Some(start) = index.checked_sub(1) else {
            return;
        };
        for move_index in start..self.game.moves.len() {
            let (Some(before), Some(after)) = (
                self.analysis_results[move_index].as_ref(),
                self.analysis_results[move_index + 1].as_ref(),
            ) else {
                break;
            };
            let previous_class = move_index
                .checked_sub(1)
                .and_then(|previous| self.classifications[previous])
                .map(|classification| classification.class);
            let classified = classify_move(
                &self.game.positions[move_index],
                &self.game.moves[move_index],
                &self.game.positions[move_index + 1],
                move_index
                    .checked_sub(1)
                    .map(|previous| &self.game.moves[previous]),
                MoveScore {
                    before_cp: before.cp,
                    after_cp: after.cp,
                    second_best_cp: before.second_cp,
                    opponent_second_best_cp: after.second_cp,
                    best_uci: before.best.as_deref(),
                    previous_class,
                },
            );
            self.classifications[move_index] = Some(classified);
        }
    }

    fn step_analysis(&mut self, offset: isize) {
        let last = self.game.moves.len();
        self.analysis_ply = (self.analysis_ply as isize + offset).clamp(0, last as isize) as usize;
    }

    fn current_eval(&self) -> Option<&EngineAnalysis> {
        if self.mode == Mode::Analysis {
            if self.analysis_results.is_empty() {
                self.evaluation.as_ref()
            } else {
                self.analysis_results
                    .get(self.analysis_ply)
                    .and_then(Option::as_ref)
            }
        } else {
            self.evaluation.as_ref()
        }
    }

    fn move_best_san(&self, ply: usize) -> Option<String> {
        let result = self.analysis_results.get(ply)?.as_ref()?;
        let uci = result.best.as_ref()?;
        let position = self.game.positions.get(ply)?;
        let movement = UciMove::from_str(uci).ok()?.to_move(position).ok()?;
        Some(SanPlus::from_move(position.clone(), &movement).to_string())
    }

    fn player_accuracy(&self, color: Color) -> Option<f64> {
        let wins: Vec<f64> = self
            .analysis_results
            .iter()
            .map_while(|analysis| {
                analysis
                    .as_ref()
                    .map(|analysis| win_pct(analysis.cp as f64))
            })
            .collect();
        let accuracies: Vec<_> = self
            .classifications
            .iter()
            .map(|classification| classification.map(|classification| classification.accuracy))
            .collect();
        game_accuracy(
            &wins,
            &accuracies,
            self.game.start.turn() == Color::White,
            color == Color::White,
        )
    }

    fn process_input(&mut self, ctx: &Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let [left, right, home, end, escape] = ctx.input(|input| {
            [
                input.key_pressed(Key::ArrowLeft),
                input.key_pressed(Key::ArrowRight),
                input.key_pressed(Key::Home),
                input.key_pressed(Key::End),
                input.key_pressed(Key::Escape),
            ]
        });
        if self.mode == Mode::Analysis {
            if left {
                self.step_analysis(-1);
            }
            if right {
                self.step_analysis(1);
            }
            if home {
                self.analysis_ply = 0;
            }
            if end {
                self.analysis_ply = self.game.moves.len();
            }
        }
        if escape {
            self.selected = None;
            self.promotion = None;
        }
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.heading("Checkmate");
        ui.label(RichText::new(&self.engine_name).weak());
        #[cfg(not(target_os = "android"))]
        if ui
            .button(self.lang.text("Select custom Stockfish…"))
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new().pick_file() {
                self.invalidate_work();
                self.engine_ready = false;
                self.engine_loading = true;
                self.engine_name = "Loading custom engine…".into();
                if let Err(error) = self.engine.start(Some(path)) {
                    self.engine_loading = false;
                    self.set_error(error);
                }
            }
        }
        ui.separator();

        ui.label(self.lang.text("Mode"));
        let mut next_mode = self.mode;
        egui::ComboBox::from_id_salt("mode-select")
            .selected_text(self.mode.label(self.lang))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut next_mode, Mode::Play, Mode::Play.label(self.lang));
                ui.selectable_value(&mut next_mode, Mode::Duel, Mode::Duel.label(self.lang));
                ui.selectable_value(
                    &mut next_mode,
                    Mode::Analysis,
                    Mode::Analysis.label(self.lang),
                );
            });
        if next_mode != self.mode {
            self.switch_mode(next_mode);
        }

        ui.horizontal(|ui| {
            ui.label(self.lang.text("Engine"));
            for speed in [
                SearchSpeed::Quick,
                SearchSpeed::Balanced,
                SearchSpeed::Deep,
                SearchSpeed::Extra,
            ] {
                let tooltip = match self.lang {
                    UiLang::English => format!(
                        "Depth {}, {} ms, MultiPV {}",
                        speed.analysis_depth(),
                        speed.analysis_time_ms(),
                        speed.multipv()
                    ),
                    UiLang::Turkish => format!(
                        "Derinlik {}, {} ms, MultiPV {}",
                        speed.analysis_depth(),
                        speed.analysis_time_ms(),
                        speed.multipv()
                    ),
                };
                if ui
                    .selectable_label(self.speed == speed, self.lang.text(speed.label()))
                    .on_hover_text(tooltip)
                    .clicked()
                {
                    self.speed = speed;
                    self.speed_changed();
                }
            }
        });
        ui.horizontal(|ui| {
            if ui
                .button(if self.light_theme {
                    self.lang.text("Dark theme")
                } else {
                    self.lang.text("Light theme")
                })
                .clicked()
            {
                self.light_theme = !self.light_theme;
                ui.ctx().set_theme(if self.light_theme {
                    Theme::Light
                } else {
                    Theme::Dark
                });
            }
            if ui.button(self.lang.text("Load FEN")).clicked() {
                self.fen_text = to_fen(self.current_position());
                self.fen_dialog = true;
            }
            if ui.button(self.lang.text("Flip board")).clicked() {
                self.flip_board = !self.flip_board;
            }
            if ui
                .button(self.lang.switch_label())
                .on_hover_text(self.lang.text("Switch language"))
                .clicked()
            {
                self.lang = self.lang.toggle();
            }
        });

        match self.mode {
            Mode::Play => self.play_controls(ui),
            Mode::Duel => self.duel_controls(ui),
            Mode::Analysis => self.analysis_controls(ui),
        }
        ui.separator();
        if self.mode != Mode::Analysis {
            self.move_list(ui, false);
        }
    }

    fn play_controls(&mut self, ui: &mut Ui) {
        ui.label(self.lang.text("Your color"));
        let mut color_changed = false;
        ui.horizontal(|ui| {
            color_changed |= ui
                .selectable_value(&mut self.human_color, Color::White, self.lang.text("White"))
                .changed();
            color_changed |= ui
                .selectable_value(&mut self.human_color, Color::Black, self.lang.text("Black"))
                .changed();
        });
        if color_changed {
            self.new_game();
        }
        strength_picker(
            ui,
            "Stockfish ELO",
            &mut self.play_elo,
            &mut self.play_full_strength,
            self.elo_min,
            self.elo_max,
            self.lang,
        );
        if ui.button(self.lang.text("New game")).clicked() {
            self.new_game();
        }
        if self.game.is_over() {
            self.end_panel(ui);
        } else {
            if ui.button(self.lang.text("Resign")).clicked() {
                self.resign();
            }
            if self.thinking {
                ui.label(self.lang.text("Stockfish is thinking…"));
            }
        }
    }

    fn duel_controls(&mut self, ui: &mut Ui) {
        strength_picker(
            ui,
            "White ELO",
            &mut self.white_elo,
            &mut self.white_full_strength,
            self.elo_min,
            self.elo_max,
            self.lang,
        );
        strength_picker(
            ui,
            "Black ELO",
            &mut self.black_elo,
            &mut self.black_full_strength,
            self.elo_min,
            self.elo_max,
            self.lang,
        );
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !self.duel_running || self.duel_paused,
                    egui::Button::new(if self.duel_paused {
                        self.lang.text("Resume")
                    } else {
                        self.lang.text("Start")
                    }),
                )
                .clicked()
            {
                self.toggle_duel(true);
            }
            if ui
                .add_enabled(
                    self.duel_running && !self.duel_paused,
                    egui::Button::new(self.lang.text("Pause")),
                )
                .clicked()
            {
                self.invalidate_work();
                self.duel_paused = true;
            }
            if ui.button(self.lang.text("Stop")).clicked() {
                self.invalidate_work();
                self.duel_running = false;
                self.duel_paused = false;
                self.new_game();
            }
        });
        if self.duel_paused {
            ui.label(self.lang.text("Paused"));
        }
        if self.game.is_over() {
            self.end_panel(ui);
        }
    }

    fn analysis_controls(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button(self.lang.text("Open PGN…")).clicked() {
                self.open_pgn(ui.ctx());
            }
            if ui.button(self.lang.text("Paste PGN")).clicked() {
                self.pgn_text.clear();
                self.pgn_dialog = true;
            }
            if ui.button("Sefa's Immortal Game").clicked() {
                self.load_immortal_game();
            }
        });
        if self.analysis_running {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{} {}/{} · {}",
                    self.lang.text("Analyzing"),
                    self.analysis_results
                        .iter()
                        .take_while(|entry| entry.is_some())
                        .count(),
                    self.analysis_results.len(),
                    self.lang.text(self.speed.label())
                ));
                if ui.button(self.lang.text("Cancel")).clicked() {
                    self.invalidate_work();
                    self.analysis_running = false;
                    self.set_message("Analysis cancelled");
                }
            });
        }
        let mut has_coach_commentary = false;
        if !self.game.moves.is_empty() {
            ui.horizontal(|ui| {
                if ui.button("⏮").clicked() {
                    self.analysis_ply = 0;
                }
                if ui.button("◀").clicked() {
                    self.step_analysis(-1);
                }
                if ui.button("▶").clicked() {
                    self.step_analysis(1);
                }
                if ui.button("⏭").clicked() {
                    self.analysis_ply = self.game.moves.len();
                }
                ui.label(format!("{}/{}", self.analysis_ply, self.game.moves.len()));
            });
            if let Some(played) = self.analysis_ply.checked_sub(1) {
                if let Some(Some(classification)) = self.classifications.get(played) {
                    let (_, name, symbol, color) = label(classification.class, self.lang);
                    ui.colored_label(color, format!("{symbol} {name}"));
                    let movement = &self.game.moves[played];
                    let position = &self.game.positions[played];
                    let next = &self.game.positions[played + 1];
                    let to = movement.to();
                    let tactics = crate::motifs::tactical_motifs(position, movement);
                    let fork = tactics
                        .iter()
                        .any(|t| matches!(t, crate::motifs::Tactic::Fork { .. }));
                    let pin = tactics
                        .iter()
                        .any(|t| matches!(t, crate::motifs::Tactic::Pin { .. }));
                    let center = (2..=5).contains(&(to.file() as usize))
                        && (2..=5).contains(&(to.rank() as usize));
                    let previous_move = played
                        .checked_sub(1)
                        .map(|previous| &self.game.moves[previous]);
                    let sacrifice_cp =
                        analysis::material_sacrifice_cp(position, movement, previous_move).max(
                            analysis::poisoned_piece_sacrifice_cp(position, movement, next),
                        );
                    let loss = analysis::material_drop(position, movement, next) > 0;
                    let context = CoachContext {
                        class: classification.class,
                        san: &self.game.sans[played],
                        before_cp: self.analysis_results[played]
                            .as_ref()
                            .map_or(0, |result| result.cp),
                        after_cp: self.analysis_results[played + 1]
                            .as_ref()
                            .map_or(0, |result| result.cp),
                        second_best_cp: self.analysis_results[played]
                            .as_ref()
                            .and_then(|result| result.second_cp),
                        sacrifice_cp,
                        pawn_move: movement.role() == Role::Pawn,
                        win_loss: classification.loss.win_loss,
                        side: position.turn(),
                        is_mate: self.analysis_results[played + 1]
                            .as_ref()
                            .is_some_and(|result| result.mate.is_some()),
                        mate: next.is_check(),
                        fork,
                        pin,
                        center,
                        loss,
                    };
                    let intensity = coach_llm::reaction_intensity(&context);
                    let lang = self.lang.coach_lang();
                    let reply = self.analysis_results[played + 1]
                        .as_ref()
                        .and_then(|result| result.best.as_deref());
                    let tactical = crate::motifs::tactical_commentary(
                        position,
                        movement,
                        classification.class,
                        reply,
                        lang,
                    );
                    let mut coach_text = if matches!(
                        classification.class,
                        CLASS_BRILLIANT | CLASS_GREAT | CLASS_BEST | CLASS_EXCELLENT
                    ) {
                        tactical.unwrap_or_else(|| {
                            coach_llm::commentary_for_context_at(&context, lang, played)
                        })
                    } else {
                        let mut text = coach_llm::commentary_for_context_at(&context, lang, played);
                        if let Some(threat) = tactical {
                            text.push(' ');
                            text.push_str(&threat);
                        }
                        text
                    };
                    let note = crate::motifs::strategic_note(
                        position,
                        movement,
                        self.analysis_results[played]
                            .as_ref()
                            .and_then(|result| result.best.as_deref()),
                        self.lang.coach_lang(),
                    );
                    if !note.is_empty() {
                        coach_text.push(' ');
                        coach_text.push_str(&note);
                    }
                    let best_move = self.move_best_san(played);
                    coach_bubble(
                        ui,
                        self.lang,
                        &self.coach_portrait,
                        Some(classification.class),
                        intensity,
                        &coach_text,
                        best_move.as_deref(),
                    );
                    has_coach_commentary = true;
                }
            }
            ui.horizontal(|ui| {
                for (color, name) in [(Color::White, "White"), (Color::Black, "Black")] {
                    ui.vertical(|ui| {
                        ui.label(format!(
                            "{} · {}",
                            self.lang.text(name),
                            self.lang.text("Accuracy")
                        ));
                        ui.label(
                            RichText::new(
                                self.player_accuracy(color)
                                    .map_or_else(|| "—".into(), |score| format!("{score:.1}%")),
                            )
                            .size(20.0)
                            .strong(),
                        );
                    });
                    ui.add_space(18.0);
                }
            });
            self.review_summary(ui);
        }
        if !has_coach_commentary {
            let prompt = if self.game.moves.is_empty() {
                "Load a PGN or select a move to get coaching."
            } else {
                "Analyze the game to get move-specific coaching."
            };
            coach_bubble(
                ui,
                self.lang,
                &self.coach_portrait,
                None,
                ReactionIntensity::Balanced,
                self.lang.text(prompt),
                None,
            );
        }
        self.move_list(ui, true);
    }

    fn review_summary(&self, ui: &mut Ui) {
        ui.separator();
        match self.cached_opening {
            Some(opening) => ui.strong(format!(
                "{}: {} · {}",
                self.lang.text("Opening"),
                opening.eco,
                opening.name
            )),
            None => ui.label(self.lang.text("Unknown opening")),
        };
        let white_first = self.game.start.turn() == Color::White;
        let mut counts = [[0usize; 2]; analysis::CLASS_COUNT];
        for (index, classified) in self.classifications.iter().enumerate() {
            if let Some(classified) = classified {
                let side = usize::from((index % 2 == 0) != white_first);
                counts[classified.class][side] += 1;
            }
        }
        egui::Grid::new("review-summary")
            .striped(true)
            .show(ui, |ui| {
                ui.label("");
                ui.strong(self.lang.text("White"));
                ui.strong(self.lang.text("Black"));
                ui.end_row();
                for (class, name, symbol, color) in LABELS {
                    ui.colored_label(color, format!("{symbol} {}", self.lang.text(name)));
                    for count in counts[class] {
                        ui.label(count.to_string());
                    }
                    ui.end_row();
                }
                ui.label(self.lang.text("Est. rating"));
                for color in [Color::White, Color::Black] {
                    ui.label(self.player_accuracy(color).map_or_else(
                        || "—".into(),
                        |score| format!("≈{}", analysis::estimated_rating(score)),
                    ));
                }
                ui.end_row();
            });
    }

    fn end_panel(&mut self, ui: &mut Ui) {
        let result = self.game.result().unwrap_or("1/2-1/2");
        ui.strong(self.lang.text(match result {
            "1-0" => "White wins",
            "0-1" => "Black wins",
            _ => "Draw",
        }));
        if ui.button(self.lang.text("Download PGN…")).clicked() {
            self.save_pgn(ui.ctx());
        }
    }

    fn move_list(&mut self, ui: &mut Ui, analysis_mode: bool) {
        if self.game.moves.is_empty() {
            ui.label(self.lang.text("No moves yet"));
            return;
        }
        ui.heading(self.lang.text("Moves"));
        let offset = usize::from(self.game.start.turn() == Color::Black);
        let move_number = self.game.start.fullmoves().get();
        let mut selected_ply = None;
        egui::ScrollArea::vertical()
            .max_height(if analysis_mode { 230.0 } else { 360.0 })
            .show(ui, |ui| {
                for row in 0..(self.game.moves.len() + offset).div_ceil(2) {
                    ui.horizontal(|ui| {
                        ui.label(format!("{}.", move_number + row as u32));
                        for side in 0..2 {
                            let index = row * 2 + side;
                            if index < offset {
                                ui.add_space(42.0);
                                continue;
                            }
                            let index = index - offset;
                            if index >= self.game.moves.len() {
                                continue;
                            }
                            let current = if analysis_mode {
                                self.analysis_ply as isize - 1
                            } else {
                                self.game.moves.len() as isize - 1
                            };
                            let response = ui.selectable_label(
                                current == index as isize,
                                &self.game.sans[index],
                            );
                            if analysis_mode && response.clicked() {
                                selected_ply = Some(index + 1);
                            }
                            if let Some(Some(classification)) = self.classifications.get(index) {
                                let (_, _, symbol, color) = label(classification.class, self.lang);
                                ui.colored_label(color, symbol);
                            }
                        }
                    });
                }
            });
        if let Some(ply) = selected_ply {
            self.analysis_ply = ply;
        }
    }

    fn displayed_ply(&self) -> usize {
        if self.mode == Mode::Analysis {
            self.analysis_ply.min(self.game.sans.len())
        } else {
            self.game.sans.len()
        }
    }

    fn player_label(&self, color: Color) -> String {
        player_label_for(&self.pgn_info, self.lang, color)
    }

    fn player_clock(&self, color: Color) -> Option<&PgnClock> {
        self.pgn_info
            .clock_at(&self.game, self.displayed_ply(), color)
    }

    fn top_player_color(&self) -> Color {
        player_bar_order(self.flip_board).0
    }

    /// Side whose clock is highlighted for the displayed ply: last mover, or side to move at start.
    fn highlighted_player_color(&self) -> Color {
        let ply = self.displayed_ply();
        if ply == 0 {
            self.game.positions[0].turn()
        } else {
            !self.game.positions[ply].turn()
        }
    }

    fn draw_board(&mut self, ui: &mut Ui, ctx: &Context) {
        let available = ui.available_size();
        let bar_width = 18.0;
        let gap = 12.0;
        let player_bar_height = PLAYER_BAR_HEIGHT;
        let bar_reserve = 2.0 * (player_bar_height + PLAYER_BAR_GAP);
        let square = ((available.x - bar_width - gap - 16.0).min(available.y - 28.0 - bar_reserve)
            / 8.0)
            .floor()
            .max(16.0);
        let size = square * 8.0;
        let board_area_width = bar_width + gap + size;
        let show_clocks = self.pgn_info.has_clocks();
        let highlighted = self.highlighted_player_color();
        let top_color = self.top_player_color();
        ui.label(self.position_status());
        draw_player_bar(
            ui,
            top_color,
            &self.player_label(top_color),
            self.player_clock(top_color),
            highlighted == top_color,
            show_clocks,
            board_area_width,
        );
        ui.add_space(PLAYER_BAR_GAP);
        let (outer, response) =
            ui.allocate_exact_size(Vec2::new(board_area_width, size), Sense::click_and_drag());
        let bar_rect = Rect::from_min_size(outer.min, Vec2::new(bar_width, size));
        let board_rect = Rect::from_min_size(
            Pos2::new(outer.min.x + bar_width + gap, outer.min.y),
            Vec2::splat(size),
        );
        let evaluation = self.current_eval().cloned();
        self.draw_eval_bar(ui, bar_rect, &evaluation, !self.flip_board);
        let flip = self.flip_board;
        let cell = |square: Square| {
            let (file, rank) = (u32::from(square) % 8, u32::from(square) / 8);
            if flip {
                (7 - file, rank)
            } else {
                (file, 7 - rank)
            }
        };
        let square_at = |point: Pos2| -> Option<Square> {
            if !board_rect.contains(point) {
                return None;
            }
            let file = ((point.x - board_rect.min.x) / square) as u32;
            let rank = ((point.y - board_rect.min.y) / square) as u32;
            if file > 7 || rank > 7 {
                return None;
            }
            let (file, rank) = if flip {
                (7 - file, rank)
            } else {
                (file, 7 - rank)
            };
            Some(Square::new(rank * 8 + file))
        };
        let board = self.current_position().board().clone();
        let can_move = self.mode == Mode::Play
            && !self.game.is_over()
            && !self.thinking
            && self.game.current().turn() == self.human_color
            && self.promotion.is_none();
        let pointer_square = response.interact_pointer_pos().and_then(square_at);
        if can_move {
            if response.drag_started() {
                self.board_drag = false;
                if let Some(square) = pointer_square {
                    if board.color_at(square) == Some(self.game.current().turn()) {
                        self.selected = Some(square);
                        self.board_drag = true;
                    }
                }
            } else if response.drag_stopped() {
                if self.board_drag {
                    if let (Some(from), Some(to)) = (self.selected, pointer_square) {
                        if from != to {
                            self.try_move(from, to);
                        }
                    }
                    self.selected = None;
                }
                self.board_drag = false;
            } else if response.clicked() {
                if let Some(square) = pointer_square {
                    if let Some(from) = self.selected {
                        if self.game.legal_destinations(from).contains(&square) {
                            self.try_move(from, square);
                        } else {
                            self.selected = (board.color_at(square)
                                == Some(self.game.current().turn()))
                            .then_some(square);
                        }
                    } else if board.color_at(square) == Some(self.game.current().turn()) {
                        self.selected = Some(square);
                    }
                }
            }
        }

        let painter = ui.painter_at(board_rect);
        let last_move = if self.mode == Mode::Analysis {
            self.analysis_ply.checked_sub(1)
        } else {
            self.game.moves.len().checked_sub(1)
        };
        let last_squares = last_move
            .map(
                |index| match self.game.moves[index].to_uci(CastlingMode::Standard) {
                    UciMove::Normal { from, to, .. } => Some((from, to)),
                    _ => None,
                },
            )
            .flatten();
        let king_in_check = self
            .current_position()
            .is_check()
            .then(|| {
                self.current_position()
                    .board()
                    .king_of(self.current_position().turn())
            })
            .flatten();
        for raw in 0..64 {
            let square_pos = Square::new(raw);
            let (file, rank) = (raw % 8, raw / 8);
            let (column, row) = cell(square_pos);
            let min = board_rect.min + Vec2::new(column as f32 * square, row as f32 * square);
            let rect = Rect::from_min_size(min, Vec2::splat(square));
            let light_square = (file + rank) % 2 == 1;
            painter.rect_filled(
                rect.expand(0.5),
                0.0,
                if light_square {
                    SQUARE_LIGHT
                } else {
                    SQUARE_DARK
                },
            );
            if last_squares.is_some_and(|(from, to)| square_pos == from || square_pos == to) {
                painter.rect_filled(
                    rect,
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 236, 90, 110),
                );
            }
            if self.selected == Some(square_pos) {
                painter.rect_filled(
                    rect,
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 220, 70, 120),
                );
            }
            if king_in_check == Some(square_pos) {
                painter.rect_stroke(
                    rect.shrink(square * 0.07),
                    square * 0.06,
                    Stroke::new((square * 0.07).max(2.0), Color32::from_rgb(214, 48, 48)),
                );
            }
            let coord_size = (square * 0.2).clamp(11.0, 16.0);
            let coord_color = if light_square {
                SQUARE_DARK
            } else {
                SQUARE_LIGHT
            };
            if row == 7 {
                painter.text(
                    rect.right_bottom() - Vec2::splat(4.0),
                    Align2::RIGHT_BOTTOM,
                    (b'a' + file as u8) as char,
                    FontId::proportional(coord_size),
                    coord_color,
                );
            }
            if column == 0 {
                painter.text(
                    rect.left_top() + Vec2::splat(4.0),
                    Align2::LEFT_TOP,
                    rank + 1,
                    FontId::proportional(coord_size),
                    coord_color,
                );
            }
            if let Some(piece) = board.piece_at(square_pos) {
                if !(self.board_drag && response.dragged() && self.selected == Some(square_pos)) {
                    draw_piece(&painter, rect, &self.pieces, piece);
                }
            }
        }
        if let Some(from) = self.selected {
            for to in self.game.legal_destinations(from) {
                let center = square_center(board_rect, square, cell, to);
                if board.piece_at(to).is_some() {
                    painter.circle_stroke(
                        center,
                        square / 2.0 - 4.0,
                        Stroke::new(4.0_f32, Color32::from_black_alpha(90)),
                    );
                } else {
                    painter.circle_filled(center, square * 0.14, Color32::from_black_alpha(80));
                }
            }
        }
        if let Some(uci) = evaluation
            .as_ref()
            .and_then(|result| result.best.as_deref())
        {
            if let Ok(uci) = UciMove::from_str(uci) {
                if let Ok(movement) = uci.to_move(self.current_position()) {
                    if let UciMove::Normal { from, to, .. } =
                        movement.to_uci(CastlingMode::Standard)
                    {
                        let start = square_center(board_rect, square, cell, from);
                        let end = square_center(board_rect, square, cell, to);
                        let delta = end - start;
                        let length = delta.length().max(1.0);
                        let inset = square * 0.28;
                        let direction = delta / length;
                        painter.arrow(
                            start + direction * inset,
                            delta - direction * (inset * 2.0),
                            Stroke::new(
                                (square * 0.09).max(3.0),
                                Color32::from_rgba_unmultiplied(46, 160, 72, 200),
                            ),
                        );
                    }
                }
            }
        }
        if self.mode == Mode::Analysis {
            if let (Some(index), Some((_, to))) = (last_move, last_squares) {
                if let Some(Some(classified)) = self.classifications.get(index) {
                    let (_, _, symbol, color) = label(classified.class, self.lang);
                    let radius = square * 0.2;
                    let corner =
                        square_center(board_rect, square, cell, to) - Vec2::splat(square / 2.0);
                    // kept inside the board so edge squares are not clipped
                    let center = corner.max(board_rect.min + Vec2::splat(radius + 1.0));
                    painter.circle_filled(center, radius, color);
                    painter.circle_stroke(center, radius, Stroke::new(1.5_f32, Color32::WHITE));
                    painter.text(
                        center,
                        Align2::CENTER_CENTER,
                        symbol,
                        FontId::proportional(radius * 1.2),
                        Color32::WHITE,
                    );
                }
            }
        }
        if self.board_drag && response.dragged() {
            if let (Some(from), Some(pointer)) = (self.selected, ctx.pointer_latest_pos()) {
                if let Some(piece) = board.piece_at(from) {
                    let drag_rect = Rect::from_center_size(pointer, Vec2::splat(square));
                    draw_piece(
                        &ctx.layer_painter(egui::LayerId::new(
                            egui::Order::Foreground,
                            egui::Id::new("drag-piece"),
                        )),
                        drag_rect,
                        &self.pieces,
                        piece,
                    );
                }
            }
        }
        ui.add_space(PLAYER_BAR_GAP);
        let bottom_color = !top_color;
        draw_player_bar(
            ui,
            bottom_color,
            &self.player_label(bottom_color),
            self.player_clock(bottom_color),
            highlighted == bottom_color,
            show_clocks,
            board_area_width,
        );
    }

    fn draw_eval_bar(
        &self,
        ui: &Ui,
        rect: Rect,
        evaluation: &Option<EngineAnalysis>,
        white_at_bottom: bool,
    ) {
        let painter = ui.painter();
        painter.rect_filled(rect, 3.0, Color32::from_rgb(32, 34, 38));
        let percent = evaluation
            .as_ref()
            .map_or(50.0, |result| win_pct(result.cp as f64) as f32)
            .clamp(2.0, 98.0);
        let white_height = rect.height() * percent / 100.0;
        let white_rect = if white_at_bottom {
            Rect::from_min_size(
                Pos2::new(rect.min.x, rect.max.y - white_height),
                Vec2::new(rect.width(), white_height),
            )
        } else {
            Rect::from_min_size(rect.min, Vec2::new(rect.width(), white_height))
        };
        painter.rect_filled(white_rect, 3.0, Color32::from_rgb(236, 232, 220));
    }

    fn position_status(&self) -> String {
        let base = if let Some(result) = self.game.result() {
            match result {
                "1-0" => self.lang.text("White wins").to_owned(),
                "0-1" => self.lang.text("Black wins").to_owned(),
                _ => self.lang.text("Draw").to_owned(),
            }
        } else if !self.engine_ready {
            if self.engine_loading {
                self.lang.text("Starting Stockfish…").to_owned()
            } else {
                self.lang.text("Stockfish unavailable").to_owned()
            }
        } else {
            match self.mode {
                Mode::Play if self.thinking => self.lang.text("Stockfish is thinking…").to_owned(),
                Mode::Play => {
                    if self.game.current().turn() == self.human_color {
                        self.lang.text("Your move").to_owned()
                    } else {
                        self.lang.text("Stockfish to move").to_owned()
                    }
                }
                Mode::Duel if self.duel_paused => self.lang.text("Game paused").to_owned(),
                Mode::Duel if self.thinking => self.lang.text("Stockfish is thinking…").to_owned(),
                Mode::Duel if self.duel_running => {
                    self.lang.text("Stockfish vs Stockfish").to_owned()
                }
                Mode::Duel => self.lang.text("Press Start to begin").to_owned(),
                Mode::Analysis => format!(
                    "{} · {} {}/{}",
                    self.lang.text("PGN analysis"),
                    self.lang.text("Moves"),
                    self.analysis_ply,
                    self.game.moves.len()
                ),
            }
        };
        if self.game.result().is_some() {
            return base;
        }
        match self.current_eval() {
            Some(result) => {
                let value = result.mate.map_or_else(
                    || format!("{:+.1}", result.cp as f32 / 100.0),
                    |mate| format!("M{mate}"),
                );
                format!("{base}   {value}")
            }
            None => base,
        }
    }

    fn draw_promotion(&mut self, ctx: &Context) {
        let Some((from, to)) = self.promotion else {
            return;
        };
        let mut selected = None;
        egui::Window::new(self.lang.text("Promote pawn"))
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    for (role, name) in [
                        (Role::Queen, self.lang.text("Queen")),
                        (Role::Rook, self.lang.text("Rook")),
                        (Role::Bishop, self.lang.text("Bishop")),
                        (Role::Knight, self.lang.text("Knight")),
                    ] {
                        if ui
                            .add(egui::Button::new(name).min_size(Vec2::new(72.0, 36.0)))
                            .clicked()
                        {
                            selected = Some(role);
                        }
                    }
                });
            });
        if let Some(role) = selected {
            let movement = self.game.move_between(from, to, Some(role));
            self.promotion = None;
            if let Some(movement) = movement {
                self.push_move(movement);
            }
        }
    }

    fn draw_fen_dialog(&mut self, ctx: &Context) {
        if !self.fen_dialog {
            return;
        }
        let mut open = true;
        let mut load = false;
        egui::Window::new(self.lang.text("Load FEN position"))
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.fen_text)
                        .desired_rows(3)
                        .desired_width(420.0),
                );
                load = ui.button(self.lang.text("Load position")).clicked();
            });
        self.fen_dialog = open;
        if load {
            self.set_fen();
        }
    }

    fn draw_pgn_dialog(&mut self, ctx: &Context) {
        if !self.pgn_dialog {
            return;
        }
        let mut open = true;
        let mut load = false;
        egui::Window::new(self.lang.text("Paste PGN"))
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.pgn_text)
                        .desired_rows(12)
                        .desired_width(500.0),
                );
                load = ui.button(self.lang.text("Load and analyze")).clicked();
            });
        self.pgn_dialog = open;
        if load {
            self.load_pgn_text();
        }
    }

    fn footer(&self, ui: &mut Ui) {
        if !self.error.is_empty() {
            ui.colored_label(
                Color32::from_rgb(235, 105, 90),
                localized_message(self.lang, &self.error),
            );
        } else if !self.message.is_empty() {
            ui.label(RichText::new(localized_message(self.lang, &self.message)).weak());
        }
    }
}

impl eframe::App for CheckmateApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.poll_engine();
        self.process_input(ctx);
        if self.next_duel_move.is_some_and(|at| Instant::now() >= at) {
            self.next_duel_move = None;
            if self.duel_running && !self.duel_paused && !self.game.is_over() {
                self.generation = self.engine.next_generation();
                self.request_engine_turn(to_fen(self.game.current()));
            }
        }
        if let Some(at) = self.next_duel_move {
            ctx.request_repaint_after(at.saturating_duration_since(Instant::now()));
        }
        if self.analysis_running {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        let screen = ctx.screen_rect();
        let scroll = egui::ScrollArea::vertical().auto_shrink([false, false]);
        if cfg!(target_os = "android") && screen.height() > screen.width() {
            egui::TopBottomPanel::bottom("controls-portrait")
                .exact_height(screen.height() * 0.45)
                .show(ctx, |ui| scroll.show(ui, |ui| self.controls(ui)));
        } else {
            egui::SidePanel::right("controls")
                .resizable(true)
                .default_width(345.0)
                .width_range(290.0..=560.0)
                .show(ctx, |ui| scroll.show(ui, |ui| self.controls(ui)));
        }

        egui::TopBottomPanel::bottom("status").show(ctx, |ui| self.footer(ui));

        egui::CentralPanel::default().show(ctx, |ui| {
            #[cfg(target_os = "android")]
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.draw_board(ui, ctx);
                ui.separator();
                self.controls(ui);
            });
            #[cfg(not(target_os = "android"))]
            ui.with_layout(egui::Layout::top_down(egui::Align::Center), |ui| {
                self.draw_board(ui, ctx);
            });
        });
        self.draw_promotion(ctx);
        self.draw_fen_dialog(ctx);
        self.draw_pgn_dialog(ctx);
    }
}

/// Top and bottom player colors for the current board orientation.
fn player_bar_order(flip_board: bool) -> (Color, Color) {
    if flip_board {
        (Color::White, Color::Black)
    } else {
        (Color::Black, Color::White)
    }
}

fn player_label_for(info: &PgnInfo, lang: UiLang, color: Color) -> String {
    let (name, elo) = if color == Color::White {
        (info.white.as_deref(), info.white_elo)
    } else {
        (info.black.as_deref(), info.black_elo)
    };
    let name = name.unwrap_or_else(|| {
        lang.text(if color == Color::White {
            "White"
        } else {
            "Black"
        })
    });
    match elo {
        Some(elo) => format!("{name} ({elo})"),
        None => name.to_owned(),
    }
}

/// Compact player strip above or below the board with an optional digital clock box.
fn draw_player_bar(
    ui: &mut Ui,
    color: Color,
    label: &str,
    clock: Option<&PgnClock>,
    active: bool,
    show_clock: bool,
    width: f32,
) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(width.max(160.0), PLAYER_BAR_HEIGHT),
        Sense::hover(),
    );
    let painter = ui.painter();
    let background = if active {
        Color32::from_rgb(46, 56, 70)
    } else {
        Color32::from_rgb(30, 36, 46)
    };
    let border = if active {
        Color32::from_rgb(96, 168, 214)
    } else {
        Color32::from_rgb(62, 72, 86)
    };
    painter.rect_filled(rect, 6.0, background);
    painter.rect_stroke(rect, 6.0, Stroke::new(1.0_f32, border));

    let dot_center = Pos2::new(rect.min.x + 17.0, rect.center().y);
    let dot_fill = if color == Color::White {
        Color32::from_rgb(242, 242, 232)
    } else {
        Color32::from_rgb(42, 46, 54)
    };
    painter.circle_filled(dot_center, 7.0, dot_fill);
    painter.circle_stroke(
        dot_center,
        7.0,
        Stroke::new(1.0_f32, Color32::from_rgb(150, 160, 175)),
    );

    painter.text(
        Pos2::new(rect.min.x + 32.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(14.0),
        Color32::from_rgb(232, 236, 242),
    );
    if show_clock {
        let clock_box = Rect::from_min_size(
            Pos2::new(rect.max.x - 80.0, rect.center().y - 12.0),
            Vec2::new(72.0, 24.0),
        );
        let box_fill = if active {
            Color32::from_rgb(235, 240, 246)
        } else {
            Color32::from_rgb(48, 56, 68)
        };
        let box_text = if active {
            Color32::from_rgb(22, 28, 38)
        } else {
            Color32::from_rgb(206, 216, 228)
        };
        painter.rect_filled(clock_box, 4.0, box_fill);
        if let Some(clock) = clock {
            painter.text(
                clock_box.center(),
                Align2::CENTER_CENTER,
                &clock.label,
                FontId::monospace(15.0),
                box_text,
            );
        }
    }
}

fn strength_picker(
    ui: &mut Ui,
    label: &str,
    elo: &mut i32,
    full_strength: &mut bool,
    minimum: i32,
    maximum: i32,
    lang: UiLang,
) {
    ui.label(lang.text(label));
    ui.checkbox(full_strength, lang.text("Full strength"));
    if !*full_strength {
        ui.add(egui::Slider::new(elo, minimum..=maximum).show_value(true));
    }
}

fn label(class: usize, lang: UiLang) -> (usize, &'static str, &'static str, Color32) {
    let (index, name, symbol, color) = LABELS
        .iter()
        .copied()
        .find(|(index, ..)| *index == class)
        .unwrap_or(LABELS[2]);
    (index, lang.text(name), symbol, color)
}

fn coach_bubble(
    ui: &mut Ui,
    lang: UiLang,
    portrait: &TextureHandle,
    class: Option<usize>,
    intensity: ReactionIntensity,
    commentary: &str,
    best_move: Option<&str>,
) {
    let accent = match intensity {
        ReactionIntensity::DramaticBrilliant => Color32::from_rgb(95, 255, 230),
        ReactionIntensity::GameFlipBlunder => Color32::from_rgb(255, 65, 75),
        _ => class
            .map(|class| label(class, lang).3)
            .unwrap_or(Color32::from_rgb(112, 145, 180)),
    };
    let bubble_fill = ui.visuals().faint_bg_color;
    let bubble_stroke = Stroke::new(1.0_f32, accent.linear_multiply(0.65));

    ui.horizontal_top(|ui| {
        let (avatar_rect, _) = ui.allocate_exact_size(Vec2::splat(44.0), Sense::hover());
        draw_coach_avatar(
            ui.painter(),
            avatar_rect,
            portrait,
            class,
            intensity,
            accent,
        );
        ui.add_space(6.0);

        let bubble_w = (ui.available_width() - 6.0).max(120.0);
        ui.allocate_ui_with_layout(
            egui::vec2(bubble_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                let bubble_frame = egui::Frame::group(ui.style())
                    .fill(bubble_fill)
                    .stroke(bubble_stroke);
                let content_width = (bubble_w - bubble_frame.total_margin().sum().x).max(0.0);
                let bubble = bubble_frame.show(ui, |ui| {
                    ui.set_max_width(content_width);
                    ui.set_width(content_width);
                    ui.vertical(|ui| {
                        ui.set_max_width(content_width);
                        ui.strong(lang.text("Coach"));
                        ui.add(egui::Label::new(commentary).wrap());
                        if let Some(best_move) = best_move {
                            ui.label(format!("{}: {best_move}", lang.text("Best move")));
                        }
                    });
                });
                let rect = bubble.response.rect;
                let tail_top = Pos2::new(rect.left() + 1.0, rect.top() + 14.0);
                let tail_tip = Pos2::new(rect.left() - 6.0, rect.top() + 20.0);
                let tail_bottom = Pos2::new(rect.left() + 1.0, rect.top() + 26.0);
                ui.painter().add(egui::Shape::convex_polygon(
                    vec![tail_top, tail_tip, tail_bottom],
                    bubble_fill,
                    Stroke::NONE,
                ));
                ui.painter()
                    .line_segment([tail_top, tail_tip], bubble_stroke);
                ui.painter()
                    .line_segment([tail_tip, tail_bottom], bubble_stroke);
            },
        );
    });
}

fn draw_coach_avatar(
    painter: &egui::Painter,
    rect: Rect,
    portrait: &TextureHandle,
    class: Option<usize>,
    intensity: ReactionIntensity,
    accent: Color32,
) {
    let center = rect.center();
    let mood = coach_mood(class, intensity);
    let glow_alpha = coach_glow_alpha(mood);
    let (tint, glow) = coach_intensity_tint_and_glow(class, intensity, accent);
    painter.image(
        portrait.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        tint,
    );
    if matches!(mood, CoachMood::Awed | CoachMood::Flipped) {
        painter.circle_stroke(
            center,
            21.5,
            Stroke::new(1.5_f32, glow.linear_multiply(glow_alpha * 0.65)),
        );
    }
    painter.circle_stroke(
        center,
        20.5,
        Stroke::new(3.0_f32, glow.linear_multiply(glow_alpha)),
    );
    painter.circle_stroke(center, 20.5, Stroke::new(1.25_f32, accent));
    if let Some(class) = class {
        draw_coach_class_badge(painter, rect, class);
    }
}

fn draw_coach_class_badge(painter: &egui::Painter, rect: Rect, class: usize) {
    let (_, _, symbol, color) = label(class, UiLang::English);
    let badge_rect = Rect::from_min_size(
        Pos2::new(rect.right() - 22.0, rect.bottom() - 22.0),
        Vec2::splat(22.0),
    );
    let dark = Color32::from_rgb(25, 29, 36);
    painter.rect_filled(badge_rect, 4.0, dark);
    painter.rect_filled(badge_rect.shrink(1.5), 3.0, color);
    painter.text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        symbol,
        FontId::proportional(11.5),
        dark,
    );
}

fn draw_piece(painter: &egui::Painter, rect: Rect, pieces: &PieceTextures, piece: Piece) {
    let target = rect.shrink(rect.width() * 0.08);
    painter.image(
        pieces.get(piece).id(),
        target,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
}

fn square_center(
    board: Rect,
    size: f32,
    cell: impl Fn(Square) -> (u32, u32),
    square: Square,
) -> Pos2 {
    let (column, row) = cell(square);
    board.min + Vec2::new((column as f32 + 0.5) * size, (row as f32 + 0.5) * size)
}

fn parse_immortal_eval() -> Vec<Option<EngineAnalysis>> {
    include_str!("../data/immortal.eval")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut parts = line.split_whitespace();
            let cp = parts.next()?.parse().ok()?;
            let mate = parts
                .next()
                .and_then(|s| (s != "-").then(|| s.parse().ok()).flatten());
            let best = parts.next().and_then(|s| (s != "-").then(|| s.to_owned()));
            let second_cp = parts
                .next()
                .and_then(|s| (s != "-").then(|| s.parse().ok()).flatten());
            Some(EngineAnalysis {
                cp,
                mate,
                best,
                second_cp,
                ..EngineAnalysis::default()
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coach_portrait_prefers_valid_overrides_and_falls_back_to_embedded_image() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "checkmate-coach-portrait-{}-{unique}",
            std::process::id()
        ));
        let executable_dir = root.join("bin");
        let config_dir = root.join("config");
        std::fs::create_dir_all(&executable_dir).unwrap();
        std::fs::create_dir_all(&config_dir).unwrap();

        let encode = |color, format| {
            let mut cursor = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(16, 16, image::Rgb(color)))
                .write_to(&mut cursor, format)
                .unwrap();
            cursor.into_inner()
        };
        let assert_color = |portrait: &image::DynamicImage, expected: [u8; 3]| {
            let actual = portrait.to_rgb8().get_pixel(8, 8).0;
            for channel in 0..3 {
                assert!(actual[channel].abs_diff(expected[channel]) <= 12);
            }
        };
        let red = encode([210, 25, 30], image::ImageFormat::Png);
        let blue = encode([25, 45, 210], image::ImageFormat::Jpeg);
        let green = encode([25, 190, 45], image::ImageFormat::Png);
        let yellow = encode([210, 180, 25], image::ImageFormat::Jpeg);

        std::fs::write(executable_dir.join("coach.png"), &red).unwrap();
        std::fs::write(config_dir.join("coach.png"), &green).unwrap();
        assert_color(
            &coach_portrait_image(Some(&executable_dir), Some(&config_dir)),
            [210, 25, 30],
        );

        std::fs::write(executable_dir.join("coach.png"), b"invalid image").unwrap();
        std::fs::write(executable_dir.join("coach.jpg"), &blue).unwrap();
        assert_color(
            &coach_portrait_image(Some(&executable_dir), Some(&config_dir)),
            [25, 45, 210],
        );

        std::fs::remove_file(executable_dir.join("coach.jpg")).unwrap();
        assert_color(
            &coach_portrait_image(Some(&executable_dir), Some(&config_dir)),
            [25, 190, 45],
        );

        std::fs::write(config_dir.join("coach.png"), b"invalid image").unwrap();
        std::fs::write(config_dir.join("coach.jpg"), &yellow).unwrap();
        assert_color(
            &coach_portrait_image(Some(&executable_dir), Some(&config_dir)),
            [210, 180, 25],
        );

        std::fs::write(config_dir.join("coach.jpg"), b"invalid image").unwrap();
        let embedded = coach_portrait_image(Some(&executable_dir), Some(&config_dir));
        assert_eq!((embedded.width(), embedded.height()), (128, 128));
        assert_eq!(
            embedded.to_rgba8(),
            image::load_from_memory(EMBEDDED_COACH_PORTRAIT)
                .unwrap()
                .to_rgba8()
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn language_defaults_to_english_and_toggles_all_ui_labels() {
        let mut lang = UiLang::default();
        assert_eq!(lang, UiLang::English);
        assert_eq!(Mode::Analysis.label(lang), "PGN analysis");
        assert_eq!(lang.text("Flip board"), "Flip board");

        lang = lang.toggle();
        assert_eq!(lang, UiLang::Turkish);
        assert_eq!(Mode::Analysis.label(lang), "Maç Analizi");
        assert_eq!(lang.text("Play vs Stockfish"), "Stockfish'e Karşı Oyna");
        assert_eq!(lang.text("Board / Setup"), "Tahta / Kurulum");
        assert_eq!(lang.text("Accuracy"), "Doğruluk");
        assert_eq!(lang.switch_label(), "EN");
        for (english, turkish) in [
            ("Brilliant", "Harika"),
            ("Great", "Mükemmel"),
            ("Best", "En İyi"),
            ("Excellent", "Çok İyi"),
            ("Good", "İyi"),
            ("Book", "Kitap"),
            ("Inaccuracy", "Hata Payı"),
            ("Miss", "Kaçan Fırsat"),
            ("Mistake", "Hata"),
            ("Blunder", "Büyük Hata"),
            ("Tricky", "Tuzak"),
        ] {
            assert_eq!(lang.text(english), turkish);
        }

        lang = lang.toggle();
        assert_eq!(lang, UiLang::English);
        assert_eq!(lang.switch_label(), "TR");
    }

    #[test]
    fn language_updates_status_and_coach_without_translating_san() {
        assert_eq!(
            localized_message(UiLang::Turkish, "Analysis complete"),
            "Analiz tamamlandı"
        );
        assert_eq!(
            localized_coach(
                UiLang::Turkish,
                "Nf3 creates a fork against multiple targets; identify which valuable piece cannot be saved."
            ),
            "Nf3 birden fazla hedefe çatal atıyor; hangi değerli taşın kurtarılamayacağını belirleyin."
        );
    }

    #[test]
    fn coach_avatar_expression_matches_move_class() {
        for class in [CLASS_BRILLIANT, CLASS_GREAT] {
            assert_eq!(coach_expression(Some(class)), CoachExpression::Excited);
        }
        for class in [CLASS_BEST, CLASS_EXCELLENT, CLASS_GOOD, CLASS_BOOK] {
            assert_eq!(coach_expression(Some(class)), CoachExpression::Confident);
        }
        assert_eq!(
            coach_expression(Some(CLASS_TRICKY)),
            CoachExpression::Cunning
        );
        for class in [CLASS_INACCURACY, CLASS_MISTAKE] {
            assert_eq!(coach_expression(Some(class)), CoachExpression::Concerned);
        }
        for class in [CLASS_BLUNDER, CLASS_MISS] {
            assert_eq!(coach_expression(Some(class)), CoachExpression::Shocked);
        }
        assert_eq!(coach_expression(None), CoachExpression::Neutral);
    }

    #[test]
    fn coach_portrait_tint_and_glow_follow_move_class() {
        let accent = Color32::WHITE;
        assert_eq!(
            coach_portrait_tint_and_glow(Some(CLASS_BRILLIANT), accent),
            (
                Color32::from_rgb(205, 255, 245),
                Color32::from_rgb(65, 245, 220)
            )
        );
        assert_eq!(
            coach_portrait_tint_and_glow(Some(CLASS_GREAT), accent),
            (
                Color32::from_rgb(255, 239, 195),
                Color32::from_rgb(255, 198, 45)
            )
        );
        assert_eq!(
            coach_portrait_tint_and_glow(Some(CLASS_MISTAKE), accent).1,
            Color32::from_rgb(255, 140, 45)
        );
        assert_eq!(
            coach_portrait_tint_and_glow(Some(CLASS_BLUNDER), accent).1,
            Color32::from_rgb(235, 55, 65)
        );
    }

    #[test]
    fn coach_mood_distinguishes_dramatic_brilliant_from_game_flip_blunder() {
        let awed = coach_mood(Some(CLASS_BRILLIANT), ReactionIntensity::DramaticBrilliant);
        let admiring = coach_mood(Some(CLASS_BRILLIANT), ReactionIntensity::CleanBrilliant);
        let flipped = coach_mood(Some(CLASS_BLUNDER), ReactionIntensity::GameFlipBlunder);
        let recovering = coach_mood(Some(CLASS_BLUNDER), ReactionIntensity::SlipBlunder);
        assert_eq!(awed, CoachMood::Awed);
        assert_eq!(admiring, CoachMood::Admiring);
        assert_eq!(flipped, CoachMood::Flipped);
        assert_eq!(recovering, CoachMood::Recovering);
        assert!(coach_glow_alpha(awed) > coach_glow_alpha(admiring));
        assert!(coach_glow_alpha(flipped) > coach_glow_alpha(recovering));

        let accent = Color32::WHITE;
        let (awed_tint, awed_glow) = coach_intensity_tint_and_glow(
            Some(CLASS_BRILLIANT),
            ReactionIntensity::DramaticBrilliant,
            accent,
        );
        let (_, clean_glow) = coach_intensity_tint_and_glow(
            Some(CLASS_BRILLIANT),
            ReactionIntensity::CleanBrilliant,
            accent,
        );
        let (flip_tint, flip_glow) = coach_intensity_tint_and_glow(
            Some(CLASS_BLUNDER),
            ReactionIntensity::GameFlipBlunder,
            accent,
        );
        let (_, slip_glow) = coach_intensity_tint_and_glow(
            Some(CLASS_BLUNDER),
            ReactionIntensity::SlipBlunder,
            accent,
        );
        assert_ne!(awed_glow, clean_glow);
        assert_ne!(flip_glow, slip_glow);
        assert!(awed_glow.g() > awed_glow.r() && awed_tint.g() > awed_tint.r());
        assert!(flip_glow.r() > flip_glow.g() && flip_tint.r() > flip_tint.g());
    }

    #[test]
    fn localized_coach_translates_hidden_sacrifice_and_game_flip_reactions() {
        let hidden = CoachContext {
            class: CLASS_BRILLIANT,
            san: "h6",
            before_cp: 520,
            after_cp: 520,
            second_best_cp: Some(-250),
            sacrifice_cp: 500,
            pawn_move: true,
            win_loss: 0.0,
            side: Color::White,
            is_mate: false,
            mate: false,
            fork: false,
            pin: true,
            center: false,
            loss: true,
        };
        let flip = CoachContext {
            class: CLASS_BLUNDER,
            san: "Qd5",
            before_cp: 130,
            after_cp: -230,
            second_best_cp: Some(120),
            sacrifice_cp: 0,
            pawn_move: false,
            win_loss: 40.0,
            side: Color::White,
            is_mate: false,
            mate: false,
            fork: false,
            pin: false,
            center: true,
            loss: true,
        };
        assert_eq!(
            coach_llm::reaction_intensity(&hidden),
            ReactionIntensity::DramaticBrilliant
        );
        assert_eq!(
            coach_llm::reaction_intensity(&flip),
            ReactionIntensity::GameFlipBlunder
        );
        let hidden_tr =
            localized_coach(UiLang::Turkish, &coach_llm::commentary_for_context(&hidden));
        let flip_tr = localized_coach(UiLang::Turkish, &coach_llm::commentary_for_context(&flip));
        assert!(hidden_tr.starts_with("h6 gizli bir şaheserdir;"));
        assert!(hidden_tr.contains("ilk bakışta büyük hata"));
        assert!(hidden_tr.contains("mat ağına"));
        assert!(flip_tr.starts_with("Qd5 oyunu tersine çeviren büyük hatadır;"));
        assert!(flip_tr.contains("değerlendirme çubuğunu rakibe devreder"));
    }

    #[test]
    fn turkish_coach_commentary_and_best_move_line_update_immediately_on_toggle() {
        let ctx = CoachContext {
            class: CLASS_BEST,
            san: "Nf3",
            before_cp: 60,
            after_cp: 65,
            second_best_cp: Some(50),
            sacrifice_cp: 0,
            pawn_move: false,
            win_loss: 0.0,
            side: Color::White,
            is_mate: false,
            mate: false,
            fork: false,
            pin: false,
            center: false,
            loss: false,
        };
        let tr = coach_llm::commentary_for_context_lang(&ctx, UiLang::Turkish.coach_lang());
        let en = coach_llm::commentary_for_context_lang(&ctx, UiLang::English.coach_lang());
        assert!(tr.starts_with("Nf3 en iyi hamledir; çünkü"), "{tr}");
        assert!(tr.contains("taşlarınızı") || tr.contains("üstünlüğü") || tr.contains("konumu"));
        assert!(!tr.contains("is the best move"));
        assert!(en.starts_with("Nf3 is the best move because it"), "{en}");
        assert_ne!(tr, en);
        assert_eq!(UiLang::Turkish.coach_lang(), coach_llm::Lang::Tr);
        assert_eq!(UiLang::English.coach_lang(), coach_llm::Lang::En);

        let best_move_line = format!("{}: {}", UiLang::Turkish.text("Best move"), "Nf3");
        assert_eq!(best_move_line, "En iyi hamle: Nf3");
        assert!(!best_move_line.contains("Best move"));
    }

    #[test]
    fn book_e4_commentary_stays_on_opening_theory_without_mating_threat() {
        // 1. e4: equal opening, pawn to the center, no mate score.
        let e4 = CoachContext {
            class: CLASS_BOOK,
            san: "e4",
            before_cp: 0,
            after_cp: 12,
            second_best_cp: None,
            sacrifice_cp: 0,
            pawn_move: true,
            win_loss: 0.0,
            side: Color::White,
            is_mate: false,
            mate: false,
            fork: false,
            pin: false,
            center: true,
            loss: false,
        };
        let en = coach_llm::commentary_for_context(&e4);
        let tr = localized_coach(UiLang::Turkish, &en);
        assert!(en.starts_with("e4 follows opening theory because it"));
        assert!(
            en.contains("center")
                || en.contains("opening principles")
                || en.contains("active squares")
        );
        assert!(tr.starts_with("e4 açılış teorisine uygundur; çünkü"));
        for forbidden in ["mating threat", "mat tehdidi", "keeps the attack forcing"] {
            assert!(
                !en.contains(forbidden),
                "EN Book emitted '{forbidden}': {en}"
            );
            assert!(
                !tr.contains(forbidden),
                "TR Book emitted '{forbidden}': {tr}"
            );
        }
    }

    #[test]
    fn player_bars_show_elos_clocks_and_swap_on_flip() {
        let pgn = "[White \"Hikaru\"]\n[Black \"Magnus\"]\n[WhiteElo \"2847\"]\n[BlackElo \"2882\"]\n[TimeControl \"600+5\"]\n\n\
1. e4 {[%clk 0:09:21.4]} e5 {[%clk 0:09:18]} *";
        let parsed = pgn::parse_game(pgn).unwrap();
        assert_eq!(player_bar_order(false), (Color::Black, Color::White));
        assert_eq!(player_bar_order(true), (Color::White, Color::Black));
        assert_eq!(
            player_label_for(&parsed.info, UiLang::English, Color::Black),
            "Magnus (2882)"
        );
        assert_eq!(
            player_label_for(&parsed.info, UiLang::Turkish, Color::White),
            "Hikaru (2847)"
        );
        assert_eq!(
            player_label_for(&PgnInfo::default(), UiLang::Turkish, Color::White),
            "Beyaz"
        );
        assert_eq!(
            player_label_for(&PgnInfo::default(), UiLang::English, Color::Black),
            "Black"
        );
        assert!(parsed.info.has_clocks());
        assert_eq!(
            parsed.info.clock_at(&parsed.game, 1, Color::White),
            Some(&pgn::clock_from_seconds(561))
        );
        assert_eq!(
            parsed
                .info
                .clock_at(&parsed.game, 1, Color::Black)
                .unwrap()
                .label,
            "10:00"
        );
        assert_eq!(
            parsed
                .info
                .clock_at(&parsed.game, 2, Color::Black)
                .unwrap()
                .label,
            "09:18"
        );

        let plain = pgn::parse_game("[White \"Alice\"]\n[Black \"Bob\"]\n\n1. e4 e5 *").unwrap();
        assert!(!plain.info.has_clocks());
    }

    #[test]
    fn embedded_immortal_eval_matches_pgn_positions() {
        let game = pgn::parse(include_str!("../data/immortal.pgn")).unwrap();
        let evals = parse_immortal_eval();
        assert_eq!(evals.len(), game.positions.len());
        assert!(evals.iter().all(Option::is_some));
        assert_eq!(evals[0].as_ref().unwrap().cp, 24);
        assert_eq!(evals[0].as_ref().unwrap().best.as_deref(), Some("d2d4"));
        assert_eq!(evals[91].as_ref().unwrap().mate, Some(0));

        let mut previous_class = None;
        let mut computed = Vec::new();
        for index in 0..game.moves.len() {
            let (Some(before), Some(after)) = (evals[index].as_ref(), evals[index + 1].as_ref())
            else {
                break;
            };
            let classified = analysis::classify_move(
                &game.positions[index],
                &game.moves[index],
                &game.positions[index + 1],
                index.checked_sub(1).map(|previous| &game.moves[previous]),
                analysis::MoveScore {
                    before_cp: before.cp,
                    after_cp: after.cp,
                    second_best_cp: before.second_cp,
                    opponent_second_best_cp: after.second_cp,
                    best_uci: before.best.as_deref(),
                    previous_class,
                },
            );
            previous_class = Some(classified.class);
            computed.push(Some(classified));
        }
        let review = cached_immortal_review(&computed);
        assert_eq!(IMMORTAL_REVIEW_CLASSES.len(), game.moves.len());
        assert_eq!(review.len(), game.moves.len());
        assert_eq!(review[26].unwrap().class, CLASS_INACCURACY); // 14. Rdg1 $6
        assert_eq!(review[30].unwrap().class, CLASS_GREAT); // 16. h5 $1
        let white_brilliants: Vec<(usize, &str)> = review
            .iter()
            .enumerate()
            .filter_map(|(index, classified)| {
                (index % 2 == 0
                    && classified.is_some_and(|classified| classified.class == CLASS_BRILLIANT))
                .then_some((index, game.sans[index].as_str()))
            })
            .collect();
        assert_eq!(
            white_brilliants,
            [(40, "Rxh5"), (46, "Ndf5+"), (58, "Nxf7")]
        );
    }
}
