//! Audio model families (`feature = "audio"`): speech synthesis, voice conditioning and shared DSP.

pub mod ace_step;
pub mod chatterbox;
pub mod decode;
pub mod mel;
pub mod qwen3_tts;
pub mod resample;
pub mod sfx;
pub mod wav_io;

#[cfg(test)]
mod test_mel;
#[cfg(test)]
mod test_pt_read;
#[cfg(test)]
mod test_resample;
#[cfg(test)]
mod test_wav_io;
