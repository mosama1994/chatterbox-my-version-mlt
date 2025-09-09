import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataclasses import dataclass
from pathlib import Path

import librosa
import torch
import perth
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from huggingface_hub import snapshot_download
from typing import Generator, Tuple, Optional
from torch import Tensor
from transformers.generation.logits_process import (
    TopPLogitsWarper, 
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor
)
from tqdm import tqdm
import time
import numpy as np
from scipy.signal import butter, filtfilt

from .models.t3 import T3
from .models.t3.modules.t3_config import T3Config
from .models.s3tokenizer import S3_SR, drop_invalid_tokens
from .models.s3gen import S3GEN_SR, S3Gen
from .models.tokenizers import MTLTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond


REPO_ID = "ResembleAI/chatterbox"

# Supported languages for the multilingual model
SUPPORTED_LANGUAGES = {
  "ar": "Arabic",
  "da": "Danish",
  "de": "German",
  "el": "Greek",
  "en": "English",
  "es": "Spanish",
  "fi": "Finnish",
  "fr": "French",
  "he": "Hebrew",
  "hi": "Hindi",
  "it": "Italian",
  "ja": "Japanese",
  "ko": "Korean",
  "ms": "Malay",
  "nl": "Dutch",
  "no": "Norwegian",
  "pl": "Polish",
  "pt": "Portuguese",
  "ru": "Russian",
  "sv": "Swedish",
  "sw": "Swahili",
  "tr": "Turkish",
  "zh": "Chinese",
}


def _ensure_BOT_EOT(text_tokens: Tensor, hp):
    B = text_tokens.size(0)
    assert (text_tokens == hp.start_text_token).int().sum() >= B, "missing start_text_token"
    assert (text_tokens == hp.stop_text_token).int().sum() >= B, "missing stop_text_token"


def punc_norm(text: str) -> str:
    """
        Quick cleanup func for punctuation from LLMs or
        containing chars not seen often in the dataset
    """
    if len(text) == 0:
        return "You need to add some text for me to talk."

    # Capitalise first letter
    if text[0].islower():
        text = text[0].upper() + text[1:]

    # Remove multiple space chars
    text = " ".join(text.split())

    # Replace uncommon/llm punc
    punc_to_replace = [
        ("...", ", "),
        ("…", ", "),
        (":", ","),
        (" - ", ", "),
        (";", ", "),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", "\""),
        ("”", "\""),
        ("‘", "'"),
        ("’", "'"),
    ]
    for old_char_sequence, new_char in punc_to_replace:
        text = text.replace(old_char_sequence, new_char)

    # Add full stop if no ending punc
    text = text.rstrip(" ")
    sentence_enders = {".", "!", "?", "-", ",","、","，","。","？","！"}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."

    return text


@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen
    - T3 conditionals:
        - speaker_emb
        - clap_emb
        - cond_prompt_speech_tokens
        - cond_prompt_speech_emb
        - emotion_adv
    - S3Gen conditionals:
        - prompt_token
        - prompt_token_len
        - prompt_feat
        - prompt_feat_len
        - embedding
    """
    t3: T3Cond
    gen: dict

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def save(self, fpath: Path):
        arg_dict = dict(
            t3=self.t3.__dict__,
            gen=self.gen
        )
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(T3Cond(**kwargs['t3']), kwargs['gen'])


@dataclass
class StreamingMetrics:
    """Metrics for streaming TTS generation"""
    latency_to_first_chunk: Optional[float] = None
    rtf: Optional[float] = None
    total_generation_time: Optional[float] = None
    total_audio_duration: Optional[float] = None
    chunk_count: int = 0


class ChatterboxMultilingualTTS:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: MTLTokenizer,
        device: str,
        conds: Conditionals = None,
    ):
        self.sr = S3GEN_SR  # sample rate of synthesized audio
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds
        self.watermarker = perth.PerthImplicitWatermarker()

    @classmethod
    def get_supported_languages(cls):
        """Return dictionary of supported language codes and names."""
        return SUPPORTED_LANGUAGES.copy()

    @classmethod
    def from_local(cls, ckpt_dir, device) -> 'ChatterboxMultilingualTTS':
        ckpt_dir = Path(ckpt_dir)

        ve = VoiceEncoder()
        ve.load_state_dict(
            torch.load(ckpt_dir / "ve.pt", weights_only=True)
        )
        ve.to(device).eval()

        t3 = T3(T3Config.multilingual())
        t3_state = load_safetensors(ckpt_dir / "t3_23lang.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(
            torch.load(ckpt_dir / "s3gen.pt", weights_only=True)
        )
        s3gen.to(device).eval()

        tokenizer = MTLTokenizer(
            str(ckpt_dir / "mtl_tokenizer.json")
        )

        conds = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            conds = Conditionals.load(builtin_voice).to(device)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(cls, device: torch.device) -> 'ChatterboxMultilingualTTS':
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main", 
                allow_patterns=["ve.pt", "t3_23lang.safetensors", "s3gen.pt", "mtl_tokenizer.json", "conds.pt", "Cangjie5_TC.json"],
                token=os.getenv("HF_TOKEN"),
            )
        )
        return cls.from_local(ckpt_dir, device)
    
    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        ## Load reference wav
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)

        ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

        s3gen_ref_wav = s3gen_ref_wav[:self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(s3gen_ref_wav, S3GEN_SR, device=self.device)

        # Speech cond prompt tokens
        t3_cond_prompt_tokens = None
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)

        # Voice-encoder speaker embedding
        ve_embed = torch.from_numpy(self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR))
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1),
        ).to(device=self.device)
        self.conds = Conditionals(t3_cond, s3gen_ref_dict)

    def generate(
        self,
        text,
        language_id,
        audio_prompt_path=None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=1.0,
    ):
        # Validate language_id
        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"Supported languages: {supported_langs}"
            )
        
        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        # Update exaggeration if needed
        if float(exaggeration) != float(self.conds.t3.emotion_adv[0, 0, 0].item()):
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(text, language_id=language_id.lower() if language_id else None).to(self.device)
        text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # Need two seqs for CFG

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        with torch.inference_mode():
            speech_tokens = self.t3.inference(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,  # TODO: use the value in config
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )
            # Extract only the conditional batch.
            speech_tokens = speech_tokens[0]

            # TODO: output becomes 1D
            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()
            watermarked_wav = self.watermarker.apply_watermark(wav, sample_rate=self.sr)
        return torch.from_numpy(watermarked_wav).unsqueeze(0)

    @torch.inference_mode() 
    def inference_stream(
        self,
        *,
        t3_cond: T3Cond,
        text_tokens: Tensor,
        initial_speech_tokens: Optional[Tensor]=None,
        # misc conditioning
        prepend_prompt_speech_tokens: Optional[Tensor]=None,
        # HF generate args
        num_return_sequences=1,
        max_new_tokens=1000,
        stop_on_eos=True, # Note: this implementation always stops on EOS
        do_sample=True,   # Note: this implementation always samples
        temperature=0.8,
        top_p=0.95,
        min_p=0.05,
        length_penalty=1.0,
        repetition_penalty=1.2,
        cfg_weight=0.5,
        chunk_size=25,  # Parameter from original streaming func
    ) -> Generator[torch.Tensor, None, None]:
        """
        Streaming version of T3 inference that yields speech tokens in chunks.
        This version incorporates all sampling and logic parameters from the 
        non-streaming `inference` method and references the model via `self.t3`.
        """
        
        # Validate / sanitize inputs (from non-streaming)
        assert prepend_prompt_speech_tokens is None, "not implemented"
        _ensure_BOT_EOT(text_tokens, self.t3.hp) # NOTE: self.t3
        text_tokens = torch.atleast_2d(text_tokens).to(dtype=torch.long, device=self.device) # NOTE: self.device is correct (belongs to wrapper)

        # Default initial speech (from non-streaming)
        if initial_speech_tokens is None:
            initial_speech_tokens = self.t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1]) # NOTE: self.t3

        # Prepare custom input embeds (from non-streaming)
        embeds, len_cond = self.t3.prepare_input_embeds( # NOTE: self.t3
            t3_cond=t3_cond,
            text_tokens=text_tokens,
            speech_tokens=initial_speech_tokens,
            cfg_weight=cfg_weight,
        )

        # Model compilation logic (from non-streaming)
        if not self.t3.compiled: # NOTE: self.t3
            from .models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer
            from .models.t3.inference.t3_hf_backend import T3HuggingfaceBackend

            # Default to None for English models, only create for multilingual
            alignment_stream_analyzer = None
            if self.t3.hp.is_multilingual: # NOTE: self.t3
                alignment_stream_analyzer = AlignmentStreamAnalyzer(
                    self.t3.tfmr, # NOTE: self.t3
                    None,
                    text_tokens_slice=(len_cond, len_cond + text_tokens.size(-1)),
                    alignment_layer_idx=9, # TODO: hparam or something?
                    eos_idx=self.t3.hp.stop_speech_token, # NOTE: self.t3
                )
                assert alignment_stream_analyzer.eos_idx == self.t3.hp.stop_speech_token # NOTE: self.t3

            patched_model = T3HuggingfaceBackend(
                config=self.t3.cfg,            # NOTE: self.t3
                llama=self.t3.tfmr,           # NOTE: self.t3
                speech_enc=self.t3.speech_emb,  # NOTE: self.t3
                speech_head=self.t3.speech_head, # NOTE: self.t3
                alignment_stream_analyzer=alignment_stream_analyzer,
            )
            self.t3.patched_model = patched_model # NOTE: self.t3
            self.t3.compiled = True              # NOTE: self.t3

        device = embeds.device

        # BOS token setup (from non-streaming)
        bos_token = torch.tensor([[self.t3.hp.start_speech_token]], dtype=torch.long, device=device) # NOTE: self.t3
        bos_embed = self.t3.speech_emb(bos_token)  # NOTE: self.t3
        bos_embed = bos_embed + self.t3.speech_pos_emb.get_fixed_embedding(0) # NOTE: self.t3
        bos_embed = torch.cat([bos_embed, bos_embed]) # batch_size=2 for CFG
        inputs_embeds = torch.cat([embeds, bos_embed], dim=1)

        # --- Streaming setup ---
        generated_ids = bos_token.clone()
        predicted = []
        chunk_buffer = []  # Buffer for holding tokens to be yielded

        # Instantiate the logits processors (from non-streaming, using params)
        top_p_warper = TopPLogitsWarper(top_p=top_p)
        min_p_warper = MinPLogitsWarper(min_p=min_p)
        repetition_penalty_processor = RepetitionPenaltyLogitsProcessor(penalty=float(repetition_penalty))

        # ---- Initial Forward Pass (from non-streaming) ----
        output = self.t3.patched_model( # NOTE: self.t3
            inputs_embeds=inputs_embeds,
            past_key_values=None,
            use_cache=True,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
        past = output.past_key_values

        # ---- Generation Loop ----
        for i in tqdm(range(max_new_tokens), desc="Streaming Sampling", dynamic_ncols=True):
            logits_step = output.logits[:, -1, :]
            
            # CFG combine (from non-streaming)
            cond   = logits_step[0:1, :]
            uncond = logits_step[1:2, :]
            cfg = torch.as_tensor(cfg_weight, device=cond.device, dtype=cond.dtype)
            logits = cond + cfg * (cond - uncond)
            
            # Apply alignment stream analyzer (from non-streaming)
            if self.t3.patched_model.alignment_stream_analyzer is not None: # NOTE: self.t3
                if logits.dim() == 1:            
                    logits = logits.unsqueeze(0) 
                last_token = generated_ids[0, -1].item() if generated_ids.size(1) > 0 else None
                # logits = self.t3.patched_model.alignment_stream_analyzer.step(logits, next_token=last_token) # NOTE: self.t3
                
                # logits, is_failing = self.t3.patched_model.alignment_stream_analyzer.step(logits, next_token=last_token)
                logits, is_failing, is_complete = self.t3.patched_model.alignment_stream_analyzer.step(logits, next_token=last_token)
                
                # NEW BLOCK: Check for the failure flag from the analyzer
#                 if is_failing:
#                     print("WARNING: Analyzer detected failure! Yielding buffer MINUS the last bad token.")

#                     # The failure was caused by the *last token* that was just added to the buffer.
#                     # We must remove it before yielding.
#                     if len(chunk_buffer) > 0:
#                         good_tokens_buffer = chunk_buffer[:-1]  # Get everything EXCEPT the last token
#                     else:
#                         good_tokens_buffer = []

#                     # Yield these "good only" tokens (if any) and mark this as the FINAL chunk
#                     if good_tokens_buffer:
#                         yield torch.cat(good_tokens_buffer, dim=1), True

#                     # Stop the loop BEFORE sampling the next token. This prevents all garbage.
#                     break

                # First, check if the analyzer says the text is "complete".
#                 if is_complete:
#                     print("Analyzer reports speech is complete. Gracefully stopping stream BEFORE garbage tail.")

#                     # The text is finished. We must stop NOW, before the model generates
#                     # the garbage tail. Yield whatever is left in the buffer.
#                     if chunk_buffer:
#                         yield torch.cat(chunk_buffer, dim=1), True  # Signal this is the final chunk
#                     break # Exit the loop
                    
                # 2. PERFORM GRACEFUL SHUTDOWN
                if is_failing:
                    print(f"WARNING: Analyzer detected failure! Aggressively truncating buffer by 3 tokens and stopping.")

                    # The analyzer only triggers *after* several bad tokens.
                    # We remove the last 3 tokens to be safe.
                    # if len(chunk_buffer) > 3:
                    #     good_tokens_buffer = chunk_buffer[:-3]  # <-- THE AGGRESSIVE CUT
                    # else:
                    #     good_tokens_buffer = [] # Not enough good tokens left to yield

                    # Yield these "good only" tokens and signal FINAL CHUNK
                    # if good_tokens_buffer:
                    #     yield torch.cat(good_tokens_buffer, dim=1), True, True  # This is (chunk, is_final_bool)
                    
                    # Stop the loop BEFORE sampling the next token.
                    # break

            # Apply processors IN ORDER (from non-streaming)
            ids_for_proc = generated_ids[:1, ...]   
            logits = repetition_penalty_processor(ids_for_proc, logits)
            
            if temperature != 1.0:
                logits = logits / temperature
                
            logits = min_p_warper(ids_for_proc, logits)
            logits = top_p_warper(ids_for_proc, logits)

            # Sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # --- THIS IS THE STREAMING LOGIC BLOCK ---
            predicted.append(next_token)
            chunk_buffer.append(next_token) # Add to chunk
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # Check for EOS token
            # if next_token.view(-1) == self.t3.hp.stop_speech_token: # NOTE: self.t3
            #     print(f"✅ EOS token detected! Stopping generation at step {i+1}")
            #     # Yield final chunk if buffer has tokens
            #     if chunk_buffer:
            #         yield torch.cat(chunk_buffer, dim=1)
            #     break # Exit loop

            # Yield chunk when buffer is full
            # if len(chunk_buffer) >= chunk_size:
            #     yield torch.cat(chunk_buffer, dim=1)
            #     chunk_buffer = [] # Reset buffer
            
            if next_token.view(-1) == self.t3.hp.stop_speech_token: 
                print(f"✅ Natural EOS token detected! ...")
                if chunk_buffer:
                    yield torch.cat(chunk_buffer, dim=1), True, False  # True = This is the final chunk
                break
                
            if len(chunk_buffer) >= chunk_size:
                yield torch.cat(chunk_buffer, dim=1), False, False  # False = Not the final chunk
                chunk_buffer = []
            # --- END OF STREAMING LOGIC BLOCK ---

            # Prepare next input (from non-streaming)
            next_token_embed = self.t3.speech_emb(next_token) # NOTE: self.t3
            next_token_embed = next_token_embed + self.t3.speech_pos_emb.get_fixed_embedding(i + 1) # NOTE: self.t3
            next_token_embed = torch.cat([next_token_embed, next_token_embed]) # For CFG

            # Forward pass with cache
            output = self.t3.patched_model( # NOTE: self.t3
                inputs_embeds=next_token_embed,
                past_key_values=past,
                output_attentions=True,
                output_hidden_states=True,
                return_dict=True,
            )
            past = output.past_key_values

        # The generator automatically stops here when the loop finishes (either by EOS or max_new_tokens)

    def _process_token_buffer(
        self,
        token_buffer,
        all_tokens_so_far,
        context_window,
        start_time,
        metrics,
        print_metrics,
        # fade_duration=0.02  # seconds to apply linear fade-in on each chunk
        fade_in_duration = 0.1,
        fade_out_duration = 0.1,
        perform_fade_in = True,
        perform_fade_out = True,
        is_final_chunk_flag: bool = False,
        failure_flag: bool = False
    ):
        # Combine buffered chunks of tokens
        new_tokens = torch.cat(token_buffer, dim=-1)
        # is_final_chunk = (new_tokens == self.t3.hp.stop_speech_token).any()

        # Build tokens_to_process by including a context window
        if len(all_tokens_so_far) > 0:
            context_tokens = (
                all_tokens_so_far[-context_window:]
                if len(all_tokens_so_far) > context_window
                else all_tokens_so_far
            )
            tokens_to_process = torch.cat([context_tokens, new_tokens], dim=-1)
            context_length = len(context_tokens)
        else:
            tokens_to_process = new_tokens
            context_length = 0

        # Drop any invalid tokens and move to the correct device
        clean_tokens = drop_invalid_tokens(tokens_to_process).to(self.device)
        if len(clean_tokens) == 0:
            return None, 0.0, False

        # Run S3Gen inference to get a waveform (1 × T)
        wav, _ = self.s3gen.inference(
            speech_tokens=clean_tokens,
            ref_dict=self.conds.gen,
        )
        wav = wav.squeeze(0).detach().cpu().numpy()

        # If we have context tokens, crop out the samples corresponding to them
        if context_length > 0:
            samples_per_token = len(wav) / len(clean_tokens)
            skip_samples = int(context_length * samples_per_token)
            audio_chunk = wav[skip_samples:]
        else:
            audio_chunk = wav

        if len(audio_chunk) == 0:
            return None, 0.0, False

        # Apply a short linear fade-in on the new chunk to smooth boundaries
        # if perform_fade_in:
        if perform_fade_in and context_length == 0:
            fade_samples = int(fade_in_duration * self.sr)
            if fade_samples > 0:
                if fade_samples > len(audio_chunk):
                    fade_samples = len(audio_chunk)
                fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=audio_chunk.dtype)
                audio_chunk[:fade_samples] *= fade_in
            
        # --- ADD THIS NEW BLOCK ---
        # If this is the final chunk (detected by the EOS token), apply a fade-out to prevent a "pop"
        if perform_fade_out and is_final_chunk_flag:
            # if is_final_chunk:
            # Based on the dev note and our tests, we assume the last 200ms
            # is the vocoder artifact tail. So, we just chop it off.
#             if failure_flag:
#                 ms_to_trim = 300  # 200ms
#                 samples_to_trim = int((ms_to_trim / 1000) * self.sr)
#                 print(f"Original audio chunk length: {len(audio_chunk)}")

#                 if len(audio_chunk) > samples_to_trim:
#                     audio_chunk = audio_chunk[:-samples_to_trim]  # This is the chop
#                     print(f"Chopping Audio. Trimming length: {samples_to_trim}. Final length: {len(audio_chunk)}")
#                 else:
#                     print(f"Trim length is greater than length of audio. Dropping audio chunk.")
#                     audio_chunk = np.array([])

            # You can re-use the same fade_out_duration or pick a slightly longer one (e.g., 0.05)
            fade_out_samples = int(fade_out_duration * self.sr) 
            if fade_out_samples > 0:
                if fade_out_samples > len(audio_chunk):
                    fade_out_samples = len(audio_chunk)

                # Create a linear ramp from 1.0 (full volume) down to 0.0 (silence)
                fade_out = np.linspace(1.0, 0.0, fade_out_samples, dtype=audio_chunk.dtype)

                # Apply this fade to the *very end* of the audio chunk
                if len(audio_chunk) > 0:
                    audio_chunk[-fade_out_samples:] *= fade_out

            # --- STEP 3: ADD SILENCE PAD (Your New Idea) ---
            # Now, add a short pad of pure silence AFTER the fade-out.
            # This makes the end of the stream feel natural and not abrupt.
            silence_duration_sec = 0.5  # Add half a second of silence
            silence_samples = int(silence_duration_sec * self.sr)

            silence_pad = np.zeros(silence_samples, dtype=audio_chunk.dtype)

            # Concatenate the final faded chunk with the new silence pad
            audio_chunk = np.concatenate((audio_chunk, silence_pad))
        # --- END OF NEW BLOCK ---

        # Compute audio duration and watermark
        audio_duration = len(audio_chunk) / self.sr
        # watermarked_chunk = self.watermarker.apply_watermark(audio_chunk, sample_rate=self.sr)
        # audio_tensor = torch.from_numpy(watermarked_chunk).unsqueeze(0)
        audio_tensor = torch.from_numpy(audio_chunk.copy()).unsqueeze(0)
        # audio_tensor = torch.from_numpy(audio_chunk).unsqueeze(0)

        # Update first‐chunk latency metric
        if metrics.chunk_count == 0:
            metrics.latency_to_first_chunk = time.time() - start_time
            if print_metrics:
                print(f"Latency to first chunk: {metrics.latency_to_first_chunk:.3f}s")

        metrics.chunk_count += 1
        return audio_tensor, audio_duration, True

    def generate_stream(
        self,
        text: str,
        language_id,
        audio_prompt_path: Optional[str] = None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=1.0,
        chunk_size: int = 25,  # Tokens per chunk
        context_window = 50,
        # fade_duration=0.02,  # seconds to apply linear fade-in on each chunk
        fade_in_duration = 0.1,
        fade_out_duration = 0.1,
        perform_fade_in = True,
        perform_fade_out = True,
        print_metrics: bool = True
    ) -> Generator[Tuple[torch.Tensor, StreamingMetrics], None, None]:
        """
        Streaming version of generate that yields audio chunks as they are generated.
        
        Args:
            text: Input text to synthesize
            audio_prompt_path: Optional path to reference audio for voice cloning
            exaggeration: Emotion exaggeration factor
            cfg_weight: Classifier-free guidance weight
            temperature: Sampling temperature
            chunk_size: Number of speech tokens per chunk
            context_window: The context passed for each chunk
            fade_duration: Seconds to apply linear fade-in on each chunk
            print_metrics: Whether to print RTF and latency metrics
            
        Yields:
            Tuple of (audio_chunk, metrics) where audio_chunk is a torch.Tensor
            and metrics contains timing information
        """
        start_time = time.time()
        metrics = StreamingMetrics()

        self.t3.compiled = False

        # Validate language_id
        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"Supported languages: {supported_langs}"
            )
        
        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        # Update exaggeration if needed
        if exaggeration != self.conds.t3.emotion_adv[0, 0, 0]:
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(text, language_id=language_id.lower() if language_id else None).to(self.device)
        text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # Need two seqs for CFG

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        total_audio_length = 0.0
        all_tokens_processed = []  # Keep track of all tokens processed so far
        
        with torch.inference_mode():
            # Stream speech tokens
            # for token_chunk in self.inference_stream(
            for token_chunk, is_final_chunk_flag, failure_flag in self.inference_stream(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                chunk_size=chunk_size,
            ):
                # Extract only the conditional batch
                token_chunk = token_chunk[0]
                
                # Process each chunk immediately
                audio_tensor, audio_duration, success = self._process_token_buffer(
                    [token_chunk],
                    all_tokens_processed,
                    context_window, 
                    start_time,
                    metrics,
                    print_metrics,
                    fade_in_duration,
                    fade_out_duration,
                    perform_fade_in,
                    perform_fade_out,
                    is_final_chunk_flag=is_final_chunk_flag,
                    failure_flag = failure_flag
                )
                
                if success:
                    total_audio_length += audio_duration
                    yield audio_tensor, metrics
                
                # Update all_tokens_processed with the new tokens
                if len(all_tokens_processed) == 0:
                    all_tokens_processed = token_chunk
                else:
                    all_tokens_processed = torch.cat([all_tokens_processed, token_chunk], dim=-1)

        # Final metrics calculation
        metrics.total_generation_time = time.time() - start_time
        metrics.total_audio_duration = total_audio_length
        if total_audio_length > 0:
            metrics.rtf = metrics.total_generation_time / total_audio_length
            if print_metrics:
                print(f"Total generation time: {metrics.total_generation_time:.3f}s")
                print(f"Total audio duration: {metrics.total_audio_duration:.3f}s")
                print(f"RTF (Real-Time Factor): {metrics.rtf:.3f}")
                print(f"Total chunks yielded: {metrics.chunk_count}")
