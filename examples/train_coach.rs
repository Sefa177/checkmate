use checkmate::{
    analysis::{
        self, CLASS_BEST, CLASS_BLUNDER, CLASS_BOOK, CLASS_BRILLIANT, CLASS_EXCELLENT, CLASS_GOOD,
        CLASS_GREAT, CLASS_INACCURACY, CLASS_MISS, CLASS_MISTAKE, CLASS_TRICKY,
    },
    coach_llm::{self, train, CoachContext, Model, Transformer},
};
use shakmaty::Color;
use std::{fs, path::Path};

/// Named contextual archetypes covering hidden sacrifices vs clean sacrifices,
/// game-flipping blunders vs slips, and class-consistent positional coaching.
struct Scenario {
    name: &'static str,
    class: usize,
    before_cp: i32,
    after_cp: i32,
    second_best_cp: Option<i32>,
    sacrifice_cp: i32,
    pawn_move: bool,
    is_mate: bool,
    mate: bool,
    fork: bool,
    pin: bool,
    center: bool,
    loss: bool,
}

const SCENARIOS: &[Scenario] = &[
    // 30. h6 !! — pawn push that leaves a rook en prise, but is the only winning move.
    Scenario {
        name: "BRILLIANT_HIDDEN",
        class: CLASS_BRILLIANT,
        before_cp: 520,
        after_cp: 520,
        second_best_cp: Some(-250),
        sacrifice_cp: 500,
        pawn_move: true,
        is_mate: false,
        mate: false,
        fork: false,
        pin: true,
        center: false,
        loss: true,
    },
    // Deep queen/rook sacrifice that looks like a blunder before the mating net appears.
    Scenario {
        name: "BRILLIANT_HIDDEN_DEEP",
        class: CLASS_BRILLIANT,
        before_cp: 380,
        after_cp: 380,
        second_best_cp: Some(-120),
        sacrifice_cp: 900,
        pawn_move: false,
        is_mate: false,
        mate: true,
        fork: false,
        pin: false,
        center: true,
        loss: true,
    },
    // Only-move piece sacrifice with a decisive gap to the second-best line.
    Scenario {
        name: "BRILLIANT_HIDDEN_ONLY_MOVE",
        class: CLASS_BRILLIANT,
        before_cp: 200,
        after_cp: 200,
        second_best_cp: Some(-400),
        sacrifice_cp: 300,
        pawn_move: false,
        is_mate: false,
        mate: true,
        fork: true,
        pin: false,
        center: false,
        loss: true,
    },
    // Direct tactical sacrifice: sharp appreciation without the blunder disguise.
    Scenario {
        name: "BRILLIANT_CLEAN",
        class: CLASS_BRILLIANT,
        before_cp: 120,
        after_cp: 120,
        second_best_cp: Some(90),
        sacrifice_cp: 300,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: true,
        pin: true,
        center: true,
        loss: true,
    },
    // Winning position handed straight to the opponent (eval bar reversal).
    Scenario {
        name: "BLUNDER_FLIP",
        class: CLASS_BLUNDER,
        before_cp: 130,
        after_cp: -230,
        second_best_cp: Some(120),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: false,
        loss: true,
    },
    Scenario {
        name: "BLUNDER_FLIP_EQUAL",
        class: CLASS_BLUNDER,
        before_cp: 10,
        after_cp: -210,
        second_best_cp: Some(5),
        sacrifice_cp: 0,
        pawn_move: true,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: true,
        loss: true,
    },
    // Already difficult position: constructive regrouping instead of shock.
    Scenario {
        name: "BLUNDER_SLIP",
        class: CLASS_BLUNDER,
        before_cp: -120,
        after_cp: -360,
        second_best_cp: Some(-100),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: true,
        fork: false,
        pin: true,
        center: false,
        loss: true,
    },
    Scenario {
        name: "GREAT_ONLY_MOVE",
        class: CLASS_GREAT,
        before_cp: -100,
        after_cp: 60,
        second_best_cp: Some(-350),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: true,
        center: false,
        loss: false,
    },
    Scenario {
        name: "BEST_INITIATIVE",
        class: CLASS_BEST,
        before_cp: 60,
        after_cp: 65,
        second_best_cp: Some(-20),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: true,
        fork: true,
        pin: false,
        center: true,
        loss: false,
    },
    Scenario {
        name: "TRICKY_TRAP",
        class: CLASS_TRICKY,
        before_cp: 20,
        after_cp: 15,
        second_best_cp: Some(-80),
        sacrifice_cp: 200,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: true,
        pin: true,
        center: false,
        loss: true,
    },
    Scenario {
        name: "MISTAKE_HANG",
        class: CLASS_MISTAKE,
        before_cp: 50,
        after_cp: -120,
        second_best_cp: Some(45),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: false,
        loss: true,
    },
    Scenario {
        name: "INACCURACY_IMPRECISE",
        class: CLASS_INACCURACY,
        before_cp: 40,
        after_cp: -30,
        second_best_cp: Some(35),
        sacrifice_cp: 0,
        pawn_move: true,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: true,
        loss: false,
    },
    Scenario {
        name: "MISS_OPPORTUNITY",
        class: CLASS_MISS,
        before_cp: 300,
        after_cp: 200,
        second_best_cp: Some(295),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: false,
        loss: false,
    },
    Scenario {
        name: "EXCELLENT_PRESSURE",
        class: CLASS_EXCELLENT,
        before_cp: 80,
        after_cp: 70,
        second_best_cp: Some(20),
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: true,
        center: true,
        loss: false,
    },
    Scenario {
        name: "GOOD_SOLID",
        class: CLASS_GOOD,
        before_cp: 30,
        after_cp: 25,
        second_best_cp: Some(10),
        sacrifice_cp: 0,
        pawn_move: true,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: false,
        loss: false,
    },
    // Clean opening theory: center claims and natural development, never tactical mate claims.
    Scenario {
        name: "BOOK_CENTER_PAWN",
        class: CLASS_BOOK,
        before_cp: 0,
        after_cp: 12,
        second_best_cp: None,
        sacrifice_cp: 0,
        pawn_move: true,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: true,
        loss: false,
    },
    Scenario {
        name: "BOOK_DEVELOPMENT",
        class: CLASS_BOOK,
        before_cp: 0,
        after_cp: 5,
        second_best_cp: None,
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: false,
        loss: false,
    },
    Scenario {
        name: "BOOK_CENTER_DEVELOPMENT",
        class: CLASS_BOOK,
        before_cp: 0,
        after_cp: 8,
        second_best_cp: None,
        sacrifice_cp: 0,
        pawn_move: false,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: true,
        loss: false,
    },
    Scenario {
        name: "BOOK_SOLID_SETUP",
        class: CLASS_BOOK,
        before_cp: 0,
        after_cp: 4,
        second_best_cp: None,
        sacrifice_cp: 0,
        pawn_move: true,
        is_mate: false,
        mate: false,
        fork: false,
        pin: false,
        center: false,
        loss: false,
    },
];

fn mirror_cp(cp: i32, side: Color) -> i32 {
    if side == Color::White {
        cp
    } else {
        -cp
    }
}

fn push_example(corpus: &mut Vec<u8>, ctx: &CoachContext<'_>) {
    corpus.extend_from_slice(coach_llm::prompt_enriched(ctx).as_bytes());
    corpus.push(coach_llm::target_enriched(ctx));
    corpus.push(b'\n');
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (ctx, dim, hid, heads, layers) = (64, 64, 172, 4, 2);
    let mut corpus = Vec::new();
    assert!(SCENARIOS.iter().all(|scenario| !scenario.name.is_empty()));

    // Legacy compact prompts stay understood alongside the enriched contextual prompts.
    for class in 0..analysis::CLASS_COUNT {
        for flags in 0..64 {
            let sacrifice = flags & 1 != 0;
            let mate = flags & 2 != 0;
            let fork = flags & 4 != 0;
            let pin = flags & 8 != 0;
            let center = flags & 16 != 0;
            let loss = flags & 32 != 0;
            let prompt = coach_llm::prompt(class, sacrifice, mate, fork, pin, center, loss);
            corpus.extend_from_slice(prompt.as_bytes());
            let target = if class == CLASS_BOOK {
                if center {
                    b'c'
                } else {
                    b'b'
                }
            } else {
                coach_llm::target_token(sacrifice, mate, fork, pin, center, loss)
            };
            corpus.push(target);
            corpus.push(b'\n');
        }
    }

    // Enriched contextual examples: both sides, 16 tactical flag combinations,
    // and three second-best gap offsets for every named coaching archetype.
    // Book examples stay on clean center/development signals with no tactical or mate flags.
    for scenario in SCENARIOS {
        let is_book = scenario.class == CLASS_BOOK;
        for side in [Color::White, Color::Black] {
            for flags in 0..16 {
                for offset in if is_book { [-4, 0, 4] } else { [-30, 0, 30] } {
                    let before_cp = mirror_cp(scenario.before_cp, side);
                    let after_cp = mirror_cp(scenario.after_cp, side);
                    let second_best_cp = if is_book {
                        None
                    } else {
                        scenario
                            .second_best_cp
                            .map(|cp| mirror_cp(cp.saturating_add(offset), side))
                    };
                    let before_win = analysis::player_win_pct(f64::from(before_cp), side);
                    let after_win = analysis::player_win_pct(f64::from(after_cp), side);
                    let context = CoachContext {
                        class: scenario.class,
                        san: "Nd5",
                        before_cp,
                        after_cp,
                        second_best_cp,
                        sacrifice_cp: scenario.sacrifice_cp,
                        pawn_move: if is_book {
                            flags & 2 != 0
                        } else {
                            scenario.pawn_move
                        },
                        win_loss: (before_win - after_win).max(0.0),
                        side,
                        is_mate: scenario.is_mate,
                        mate: if is_book {
                            false
                        } else {
                            scenario.mate || flags & 1 != 0
                        },
                        fork: if is_book {
                            false
                        } else {
                            scenario.fork || flags & 2 != 0
                        },
                        pin: if is_book {
                            false
                        } else {
                            scenario.pin || flags & 4 != 0
                        },
                        center: if is_book {
                            flags & 1 != 0
                        } else {
                            scenario.center || flags & 8 != 0
                        },
                        loss: if is_book {
                            false
                        } else {
                            scenario.loss || (flags & 1 != 0 && scenario.class == CLASS_BLUNDER)
                        },
                    };
                    push_example(&mut corpus, &context);
                }
            }
        }
    }

    let mut model = Transformer::new(ctx, dim, hid, heads, layers, 4, 0x4348_4553_5343_4f41);
    train::train(
        &mut model,
        &corpus,
        ctx,
        &train::Cfg {
            steps: 128,
            micro: 4,
            accum: 1,
            lr: 0.002,
            warmup: 4,
            wd: 0.01,
            clip: 1.0,
            log_every: 128,
            save_every: 128,
            max_ram_mb: 512.0,
            seed: 0x4348_4553_5343_4f41,
            out: "target/coach-training".into(),
        },
    )
    .map_err(std::io::Error::other)?;

    let weights = fs::read("target/coach-training/weights.bin")?;
    if weights.len() >= 500_000 {
        return Err("trained coach weights exceed the 500 KB limit".into());
    }
    let loaded = Transformer::load_bytes(&weights).map_err(std::io::Error::other)?;
    if loaded.shape()
        != [
            ctx as u32,
            dim as u32,
            hid as u32,
            heads as u32,
            layers as u32,
        ]
    {
        return Err("trained HLM2 dimensions do not match the requested model".into());
    }
    fs::write(Path::new("data/coach_weights.bin"), weights)?;
    Ok(())
}
