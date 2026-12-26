use crate::board::{parse_fen, to_fen, Game};
use pgn_reader::{BufferedReader, RawComment, RawHeader, SanPlus, Skip, Visitor};
use shakmaty::{Chess, Color, Position};

/// Remaining time captured from a `[%clk ...]` comment after a ply.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PgnClock {
    pub seconds: u32,
    pub label: String,
}

/// Player tags, time control, and per-ply clocks extracted from a PGN.
#[derive(Clone, Debug, Default)]
pub struct PgnInfo {
    pub white: Option<String>,
    pub black: Option<String>,
    pub white_elo: Option<i32>,
    pub black_elo: Option<i32>,
    pub time_control: Option<String>,
    /// Initial time from `TimeControl` (seconds), used when a ply has no `[%clk]`.
    pub initial_clock: Option<PgnClock>,
    /// Clocks after each ply, aligned with `Game::sans`.
    pub clocks: Vec<Option<PgnClock>>,
}

impl PgnInfo {
    pub fn has_clocks(&self) -> bool {
        self.initial_clock.is_some() || self.clocks.iter().any(Option::is_some)
    }

    /// Remaining clock for `color` at `ply` (0 = starting position).
    pub fn clock_at(&self, game: &Game, ply: usize, color: Color) -> Option<&PgnClock> {
        let mut index = ply.min(game.sans.len());
        while index > 0 {
            if game.positions[index - 1].turn() == color {
                return self.clocks.get(index - 1).and_then(Option::as_ref);
            }
            index -= 1;
        }
        self.initial_clock.as_ref()
    }
}

/// PGN with its move history and metadata/clock information preserved.
#[derive(Clone)]
pub struct ParsedGame {
    pub game: Game,
    pub info: PgnInfo,
}

struct PgnVisitor {
    parsed: ParsedGame,
    error: Option<String>,
}

impl PgnVisitor {
    fn last_clock_for_mover(&self) -> Option<PgnClock> {
        self.parsed
            .info
            .clocks
            .iter()
            .rev()
            .nth(1)
            .and_then(Option::as_ref)
            .cloned()
            .or_else(|| self.parsed.info.initial_clock.clone())
    }
}

impl Visitor for PgnVisitor {
    type Result = ();

    fn header(&mut self, key: &[u8], value: RawHeader<'_>) {
        let value = decode_header(&value);
        match key {
            b"FEN" => match parse_fen(&value) {
                Ok(position) => self.parsed.game = Game::new(position),
                Err(error) => self.error = Some(error),
            },
            b"White" => self.parsed.info.white = non_empty(value),
            b"Black" => self.parsed.info.black = non_empty(value),
            b"WhiteElo" => self.parsed.info.white_elo = parse_elo(&value),
            b"BlackElo" => self.parsed.info.black_elo = parse_elo(&value),
            b"TimeControl" => {
                let time_control = non_empty(value);
                self.parsed.info.initial_clock = time_control
                    .as_deref()
                    .and_then(initial_seconds)
                    .map(clock_from_seconds);
                self.parsed.info.time_control = time_control;
            }
            _ => {}
        }
    }

    fn comment(&mut self, comment: RawComment<'_>) {
        if self.error.is_some() {
            return;
        }
        let text = String::from_utf8_lossy(comment.as_bytes());
        if let Some(clock) = parse_clock_tag(&text) {
            if let Some(last) = self.parsed.info.clocks.last_mut() {
                *last = Some(clock);
            }
        }
    }

    fn begin_variation(&mut self) -> Skip {
        Skip(true)
    }

    fn san(&mut self, san: SanPlus) {
        if self.error.is_some() {
            return;
        }
        let movement = match san.san.to_move(self.parsed.game.current()) {
            Ok(movement) => movement,
            Err(error) => {
                self.error = Some(format!("Illegal PGN move: {error}"));
                return;
            }
        };
        if let Err(error) = self.parsed.game.push(movement) {
            self.error = Some(error);
            return;
        }
        // No [%clk] on this ply: carry forward this player's last clock or TimeControl start.
        self.parsed.info.clocks.push(self.last_clock_for_mover());
    }

    fn end_game(&mut self) {}
}

fn decode_header(value: &RawHeader<'_>) -> String {
    String::from_utf8_lossy(&value.decode()).trim().to_owned()
}

fn non_empty(value: String) -> Option<String> {
    if value.is_empty() || value == "?" || value == "-" {
        None
    } else {
        Some(value)
    }
}

fn parse_elo(value: &str) -> Option<i32> {
    let elo = value.parse::<i32>().ok()?;
    (elo > 0 && elo < 10_000).then_some(elo)
}

fn initial_seconds(time_control: &str) -> Option<u32> {
    let base = time_control.split('+').next()?.rsplit('/').next()?;
    let seconds = base.trim().parse::<u32>().ok()?;
    (seconds > 0).then_some(seconds)
}

pub fn format_clock(seconds: u32) -> String {
    let hours = seconds / 3600;
    let minutes = (seconds % 3600) / 60;
    let secs = seconds % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes:02}:{secs:02}")
    }
}

pub fn clock_from_seconds(seconds: u32) -> PgnClock {
    PgnClock {
        seconds,
        label: format_clock(seconds),
    }
}

/// Parse a PGN comment such as `"[%clk 0:09:21.4]"` or `"[%clk 9:21]"`.
pub fn parse_clock_tag(comment: &str) -> Option<PgnClock> {
    let start = comment.find("[%clk")?;
    let rest = &comment[start + "[%clk".len()..];
    let end = rest.find(']')?;
    let value = rest[..end].trim();
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    if !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let parts: Vec<&str> = whole.split(':').map(str::trim).collect();
    if parts.is_empty() || parts.len() > 3 || parts.iter().any(|part| !is_digits(part)) {
        return None;
    }
    let seconds = match parts.as_slice() {
        [minutes, secs] => {
            let minutes = minutes.parse::<u32>().ok()?;
            let secs = secs.parse::<u32>().ok()?;
            if secs >= 60 {
                return None;
            }
            minutes * 60 + secs
        }
        [hours, minutes, secs] => {
            let hours = hours.parse::<u32>().ok()?;
            let minutes = minutes.parse::<u32>().ok()?;
            let secs = secs.parse::<u32>().ok()?;
            if minutes >= 60 || secs >= 60 {
                return None;
            }
            hours * 3600 + minutes * 60 + secs
        }
        _ => return None,
    };
    Some(clock_from_seconds(seconds))
}

fn is_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

pub fn parse_game(text: &str) -> Result<ParsedGame, String> {
    let mut visitor = PgnVisitor {
        parsed: ParsedGame {
            game: Game::default(),
            info: PgnInfo::default(),
        },
        error: None,
    };
    BufferedReader::new_cursor(text.as_bytes())
        .read_game(&mut visitor)
        .map_err(|error| format!("Could not parse PGN: {error}"))?
        .ok_or_else(|| "No PGN game found".to_owned())?;
    if let Some(error) = visitor.error {
        return Err(error);
    }
    if visitor.parsed.game.moves.is_empty() {
        return Err("The PGN contains no legal moves".to_owned());
    }
    Ok(visitor.parsed)
}

pub fn parse(text: &str) -> Result<Game, String> {
    parse_game(text).map(|parsed| parsed.game)
}

pub fn export(game: &Game, result: &str, event: &str, elos: [Option<i32>; 2]) -> String {
    let [white, black] = elos.map(|elo| if elo.is_some() { "Stockfish" } else { "Player" });
    let mut output = format!(
        "[Event \"{}\"]\n[Site \"Local\"]\n[Date \"{}\"]\n[Round \"-\"]\n[White \"{}\"]\n[Black \"{}\"]\n[Result \"{}\"]\n",
        escape_tag(event),
        utc_date(),
        white,
        black,
        result
    );
    for (tag, elo) in [("WhiteElo", elos[0]), ("BlackElo", elos[1])] {
        if let Some(elo) = elo {
            output.push_str(&format!("[{tag} \"{elo}\"]\n"));
        }
    }
    if game.start != Chess::default() {
        output.push_str(&format!(
            "[SetUp \"1\"]\n[FEN \"{}\"]\n",
            escape_tag(&to_fen(&game.start))
        ));
    }
    output.push('\n');

    let mut move_number = game.start.fullmoves().get();
    let mut white_to_move = game.start.turn() == Color::White;
    for (index, san) in game.sans.iter().enumerate() {
        if white_to_move {
            output.push_str(&format!("{move_number}. "));
        } else if index == 0 {
            output.push_str(&format!("{move_number}... "));
        }
        output.push_str(san);
        output.push(' ');
        if !white_to_move {
            move_number += 1;
        }
        white_to_move = !white_to_move;
    }
    output.push_str(result);
    output.push('\n');
    output
}

pub fn read_file(path: &std::path::Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|error| format!("Could not read PGN: {error}"))
}

pub fn write_file(path: &std::path::Path, contents: &str) -> Result<(), String> {
    std::fs::write(path, contents).map_err(|error| format!("Could not save PGN: {error}"))
}

fn escape_tag(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn utc_date() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs() / 86_400)
        + 719_468;
    let era = days / 146_097;
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - day_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    format!(
        "{}.{:02}.{:02}",
        year + u64::from(month <= 2),
        month,
        day_of_year - (153 * month_prime + 2) / 5 + 1
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pgn_round_trips_a_fen_start_and_headers() {
        let start = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 7";
        let text = format!("[SetUp \"1\"]\n[FEN \"{start}\"]\n\n7... Kd7 8. e4 *");
        let game = parse(&text).unwrap();
        let output = export(&game, "*", "Test game", [None, Some(1_500)]);
        assert!(output.contains("[SetUp \"1\"]"));
        assert!(output.contains(&format!("[FEN \"{start}\"]")));
        assert!(output.contains("[BlackElo \"1500\"]"));
        assert_eq!(parse(&output).unwrap().sans, game.sans);
    }

    #[test]
    fn parses_player_tags_elos_and_per_ply_clocks() {
        let text = "[White \"Hikaru\"]\n[Black \"Magnus\"]\n[WhiteElo \"2847\"]\n[BlackElo \"2882\"]\n[TimeControl \"600+5\"]\n\n\
1. e4 {[%clk 0:09:58.2]} e5 {[%clk 0:09:55.6]} 2. Nf3 {[%clk 0:09:50]} Nc6 {[%clk 0:09:48.1]} \
3. Bb5 {[%clk 0:09:45]} *";
        let parsed = parse_game(text).unwrap();
        assert_eq!(parsed.info.white.as_deref(), Some("Hikaru"));
        assert_eq!(parsed.info.black.as_deref(), Some("Magnus"));
        assert_eq!(parsed.info.white_elo, Some(2847));
        assert_eq!(parsed.info.black_elo, Some(2882));
        assert_eq!(parsed.info.time_control.as_deref(), Some("600+5"));
        assert_eq!(parsed.info.initial_clock, Some(clock_from_seconds(600)));
        assert_eq!(parsed.info.clocks.len(), parsed.game.sans.len());
        assert_eq!(
            parse_clock_tag("[%clk 0:09:21.4]"),
            Some(clock_from_seconds(561))
        );
        assert_eq!(
            parse_clock_tag("[%clk 9:21]"),
            Some(clock_from_seconds(561))
        );
        assert_eq!(
            parse_clock_tag("[%clk 1:32:10]"),
            Some(clock_from_seconds(5530))
        );
        assert_eq!(parse_clock_tag("[%clk 0:09:61]"), None);
        assert_eq!(parsed.info.clocks[0], Some(clock_from_seconds(598)));
        assert_eq!(parsed.info.clocks[1], Some(clock_from_seconds(595)));
        assert_eq!(parsed.info.clocks[2], Some(clock_from_seconds(590)));
        assert_eq!(parsed.info.clocks[3], Some(clock_from_seconds(588)));
        assert_eq!(parsed.info.clocks[4], Some(clock_from_seconds(585)));
        assert_eq!(
            parsed.info.clock_at(&parsed.game, 5, Color::White),
            Some(&clock_from_seconds(585))
        );
        assert_eq!(
            parsed.info.clock_at(&parsed.game, 5, Color::Black),
            Some(&clock_from_seconds(588))
        );
    }

    #[test]
    fn carries_previous_clock_forward_and_hides_clocks_without_data() {
        let with_gap =
            "[TimeControl \"300\"]\n\n1. e4 {[%clk 0:04:55]} e5 2. Nf3 {[%clk 0:04:40]} *";
        let parsed = parse_game(with_gap).unwrap();
        assert_eq!(parsed.info.clocks[0], Some(clock_from_seconds(295)));
        // Black's ply inherits its own previous clock (initial 300s).
        assert_eq!(parsed.info.clocks[1], Some(clock_from_seconds(300)));
        // White's ply inherits 280s from ply 2, not Black's 300s.
        assert_eq!(parsed.info.clocks[2], Some(clock_from_seconds(280)));
        assert!(parsed.info.has_clocks());

        let no_clock = "[White \"Alice\"]\n[Black \"Bob\"]\n\n1. e4 e5 *";
        let plain = parse_game(no_clock).unwrap();
        assert_eq!(plain.info.white.as_deref(), Some("Alice"));
        assert_eq!(plain.info.black.as_deref(), Some("Bob"));
        assert!(!plain.info.has_clocks());
        assert!(plain.info.clocks.iter().all(Option::is_none));
        assert_eq!(plain.info.white_elo, None);
        assert_eq!(plain.info.black_elo, None);
    }
}
