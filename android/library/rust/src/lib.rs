//! JNI glue for the Android library.
//!
//! Deliberately dumb: no state, no JSON, no thresholds. Kotlin hands over an array of texts and
//! gets back one flat `float[]` of [`STRIDE`] values per text; labels and thresholds are applied
//! on the Kotlin side. Every entry point catches panics and turns them into a Java exception,
//! because unwinding across the JNI boundary would abort the app.
//!
//! Row layout per text: `[ai_probability, num_chunks, chunk_dispersion, token_count,
//! ai_share, human_share, ai_assisted_share, verdict_and_flags]`. `chunk_dispersion` is `NaN` for
//! single-chunk texts. `verdict_and_flags` packs the 2-bit verdict (`0=Human, 1=AI, 2=Mixed,
//! 3=Uncertain`) in bits 0..2, warning flags (`short_text=4, mixed_content=8, truncated=16`) in
//! bits 2..5, the 2-bit basis (`0=score, 1=spans, 2=contradiction`) in bits 5..7, and the strength
//! (`0=clear, 1=close`) in bit 7. A blank
//! text yields a row of all `NaN`.

#![expect(
    clippy::missing_const_for_fn,
    reason = "JNI entry points are called by the JVM, never const-evaluated"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use is_it_slop::{
    Basis, Classification, DOC_AI_THRESHOLD, DOC_HUMAN_THRESHOLD, Detector, Error, MODEL_VERSION,
    Strength, Warnings,
};
use jni::{
    Env, EnvUnowned,
    errors::ThrowRuntimeExAndDefault,
    jni_str,
    objects::{JClass, JObjectArray, JString},
    strings::JNIString,
    sys::{jfloat, jfloatArray, jstring},
};

/// Floats per text in the array returned by `predictEach`.
pub const STRIDE: usize = 8;

fn pack_verdict_and_flags(
    class: Classification,
    basis: Basis,
    strength: Strength,
    warnings: Warnings,
) -> f32 {
    let verdict: u8 = match class {
        Classification::Human => 0,
        Classification::AI => 1,
        Classification::Mixed => 2,
        _ => 3,
    };
    let basis: u8 = match basis {
        Basis::Score => 0,
        Basis::Spans => 1,
        Basis::Contradiction => 2,
        // Thresholds are applied on the Kotlin side; the native detector never has one.
        _ => unreachable!("the Android detector has no custom threshold"),
    };
    let flags = (u8::from(warnings.short_text) << 2)
        | (u8::from(warnings.mixed_content) << 3)
        | (u8::from(warnings.truncated) << 4);
    let strength: u8 = match strength {
        Strength::Clear => 0,
        _ => 1,
    };
    f32::from(verdict | flags | (basis << 5) | (strength << 7))
}

/// Predict every text (concurrently, one result per text) into the flat row layout above.
///
/// Blank texts produce a row of `NaN`s; any other pipeline error is returned so the JNI boundary
/// throws a Java exception instead of silently decoding it as blank.
///
/// # Errors
///
/// Returns any non-[`Error::EmptyInput`] error from the inference pipeline.
pub fn predict_rows<T: AsRef<str>>(texts: &[T]) -> Result<Vec<f32>, Error> {
    let mut rows = Vec::with_capacity(texts.len() * STRIDE);
    for result in Detector::new().analyze_each(texts) {
        match result {
            Ok(p) => {
                let shares = p.shares();
                let packed = pack_verdict_and_flags(
                    p.classification(),
                    p.basis(),
                    p.strength(),
                    p.warnings(),
                );
                rows.extend_from_slice(&[
                    p.ai_probability(),
                    f32::from(u16::try_from(p.num_chunks()).expect("chunk count fits u16")),
                    p.chunk_dispersion().unwrap_or(f32::NAN),
                    // Clamped to 65,535: the encoder's cap is one token more.
                    f32::from(u16::try_from(p.token_count()).unwrap_or(u16::MAX)),
                    shares.ai(),
                    shares.human(),
                    shares.ai_assisted(),
                    packed,
                ]);
            }
            Err(Error::EmptyInput) => rows.extend_from_slice(&[f32::NAN; STRIDE]),
            Err(other) => return Err(other),
        }
    }
    Ok(rows)
}

/// Run `body`, converting an `Err` or a panic into a thrown `IllegalStateException` and a null
/// return.
fn guarded<R>(
    env: &mut Env<'_>,
    null: R,
    body: impl FnOnce(&mut Env<'_>) -> Result<R, String>,
) -> R {
    let outcome = catch_unwind(AssertUnwindSafe(|| body(env)));
    let message = match outcome {
        Ok(Ok(value)) => return value,
        Ok(Err(message)) => message,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .map_or_else(
                || "native panic".to_owned(),
                |m| format!("native panic: {m}"),
            ),
    };
    // If throwing itself fails there is nothing more we can do.
    let _ = env.throw_new(
        jni_str!("java/lang/IllegalStateException"),
        JNIString::new(message),
    );
    null
}

fn read_texts(
    env: &mut Env<'_>,
    texts: &JObjectArray<'_, JString<'_>>,
) -> Result<Vec<String>, String> {
    let len = texts.len(env).map_err(|e| e.to_string())?;
    (0..len)
        .map(|i| {
            let element = texts.get_element(env, i).map_err(|e| e.to_string())?;
            element.try_to_string(env).map_err(|e| e.to_string())
        })
        .collect()
}

/// `NativeBridge.predictEach(texts: Array<String>): FloatArray`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_predictEach<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    texts: JObjectArray<'local, JString<'local>>,
) -> jfloatArray {
    env.with_env(|env| -> jni::errors::Result<jfloatArray> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            let texts = read_texts(env, &texts)?;
            let rows = predict_rows(&texts).map_err(|e| e.to_string())?;
            let array = env.new_float_array(rows.len()).map_err(|e| e.to_string())?;
            array.set_region(env, 0, &rows).map_err(|e| e.to_string())?;
            Ok(array.into_raw())
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.modelVersion(): String`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_modelVersion<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jstring {
    env.with_env(|env| -> jni::errors::Result<jstring> {
        Ok(guarded(env, std::ptr::null_mut(), |env| {
            env.new_string(MODEL_VERSION)
                .map(JString::into_raw)
                .map_err(|e| e.to_string())
        }))
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `NativeBridge.docAiThreshold(): Float`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_docAiThreshold<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jfloat {
    DOC_AI_THRESHOLD
}

/// `NativeBridge.docHumanThreshold(): Float`
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_sambroomy_isitslop_NativeBridge_docHumanThreshold<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> jfloat {
    DOC_HUMAN_THRESHOLD
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_one_per_text_with_nan_for_blank() {
        let rows = predict_rows(&["Some reasonable text to look at.", "", "Another sentence."])
            .expect("predict_rows succeeds");

        assert_eq!(rows.len(), 3 * STRIDE);
        let (first, rest) = rows.split_at(STRIDE);
        let (blank, last) = rest.split_at(STRIDE);

        assert!((0.0..=1.0).contains(&first[0]));
        assert!(first[1] >= 1.0, "at least one chunk");
        assert!(blank.iter().all(|v| v.is_nan()));
        assert!((0.0..=1.0).contains(&last[0]));
    }

    #[test]
    fn verdict_flags_basis_and_strength_pack_into_their_bits() {
        let text = "See you at 3pm by the station.";
        let analysis = Detector::new().analyze(text).expect("analysis succeeds");
        let rows = predict_rows(&[text]).expect("predict_rows succeeds");
        let expected = pack_verdict_and_flags(
            analysis.classification(),
            analysis.basis(),
            analysis.strength(),
            analysis.warnings(),
        );
        assert!((rows[STRIDE - 1] - expected).abs() < f32::EPSILON);
        // A short Uncertain text: Uncertain (3) + short_text (4) + score (0 << 5) + close (1 << 7).
        assert!(
            (rows[STRIDE - 1] - 135.0).abs() < f32::EPSILON,
            "{}",
            rows[STRIDE - 1]
        );
    }

    #[test]
    fn empty_input_gives_empty_output() {
        assert_eq!(
            predict_rows::<&str>(&[])
                .expect("empty input succeeds")
                .len(),
            0
        );
    }
}
