"""CapX: wearer-conditioned gesture recognition from a 2-channel strain signal.

A window is encoded into capsules by cross-attending sensor and joint tokens.
A competitive binder reduces them to ``num_summary`` summary capsules built from
a reference set of the wearer's own windows -- the wearer's conditioning code.
Cross-modal decoders then reconstruct each modality from the other *given* those
capsules, so the action embedding only carries the residual: the gesture.

The same module serves both training stages; which objective is active is set by
``set_paired_mode``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L

from .geometry import JOINT_DIM


class PositionalEncoding(nn.Module):
    """Sinusoidal position encoding over the 32-frame window."""
    def __init__(self, dim, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1), :].unsqueeze(0)


class TokenTypeEmbedding(nn.Module):
    """A learned offset marking a token as sensor or joint."""
    def __init__(self, dim):
        super().__init__()
        self.sensor_token = nn.Parameter(torch.randn(1, 1, dim))
        self.joint_token = nn.Parameter(torch.randn(1, 1, dim))

    def forward(self, x, token_type: str):
        token = self.sensor_token if token_type == "sensor" else self.joint_token
        return x + token


class PairwiseCrossCapsuleEncoder(nn.Module):
    """One capsule per (sensor token, joint token) pair, by cross-attention."""
    def __init__(self, input_dim, capsule_dim=128, num_capsules=8, heads=4,
                 preserve_temporal=False, window_size=32):
        super().__init__()
        self.token_embed = TokenTypeEmbedding(input_dim)
        self.cross_attn = nn.MultiheadAttention(input_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.ReLU(),
            nn.Linear(input_dim * 2, input_dim)
        )
        self.preserve_temporal = preserve_temporal
        self.window_size = window_size

        proj_in = input_dim * window_size if preserve_temporal else input_dim
        self.proj = nn.Linear(proj_in, capsule_dim * num_capsules)
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim

    def forward(self, sensor_emb, joint_emb):
        B, P, W, D = sensor_emb.shape
        sensor_seq = sensor_emb.view(B * P, W, D)
        joint_seq = joint_emb.view(B * P, W, D)

        sensor_seq = self.token_embed(sensor_seq, "sensor")
        joint_seq = self.token_embed(joint_seq, "joint")

        attn_out, _ = self.cross_attn(sensor_seq, joint_seq, joint_seq)
        fused = self.norm(sensor_seq + attn_out)
        fused = fused + self.mlp(fused)

        if self.preserve_temporal:
            pooled = fused.reshape(B * P, W * D)
        else:
            pooled = fused.mean(dim=1)
        caps = self.proj(pooled).view(B, P, self.num_capsules, self.capsule_dim)
        return caps


class CompetitiveSetBinder(nn.Module):
    """Compresses a variable-size set of capsules into a fixed number of
    summary capsules by competitive assignment: each input token is softly
    routed to exactly one summary slot, so slots specialise instead of all
    averaging the same thing.
    """

    def __init__(self, capsule_dim=32, num_latents=8, iters=3, eps=1e-8,
                 hidden_dim=None, use_gru=False):
        super().__init__()
        self.num_latents = num_latents
        self.iters = iters
        self.eps = eps
        self.scale = capsule_dim ** -0.5
        hid = max(capsule_dim, hidden_dim or capsule_dim)
        self.latents = nn.Parameter(torch.randn(1, num_latents, capsule_dim) * 0.02)
        self.to_q = nn.Linear(capsule_dim, capsule_dim)
        self.to_k = nn.Linear(capsule_dim, capsule_dim)
        self.to_v = nn.Linear(capsule_dim, capsule_dim)
        self.norm_input = nn.LayerNorm(capsule_dim)
        self.norm_slots = nn.LayerNorm(capsule_dim)
        self.norm_pre_ff = nn.LayerNorm(capsule_dim)
        self.mlp = nn.Sequential(
            nn.Linear(capsule_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, capsule_dim),
        )
        self.gru = nn.GRUCell(capsule_dim, capsule_dim) if use_gru else None

    def forward(self, capsules):
        B, P, C, D = capsules.shape
        tokens = self.norm_input(capsules.reshape(B, P * C, D))
        k, v = self.to_k(tokens), self.to_v(tokens)
        slots = self.latents.expand(B, -1, -1).contiguous()

        for _ in range(self.iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))
            dots = torch.einsum("bid,bjd->bij", q, k) * self.scale
            attn = dots.softmax(dim=1) + self.eps          # compete over slots
            attn = attn / attn.sum(dim=-1, keepdim=True)   # then normalise per slot
            updates = torch.einsum("bjd,bij->bid", v, attn)
            if self.gru is not None:
                slots = self.gru(updates.reshape(-1, D),
                                 slots_prev.reshape(-1, D)).reshape(B, -1, D)
            else:
                slots = slots_prev + updates
            slots = slots + self.mlp(self.norm_pre_ff(slots))
        return slots


class CombinedCapsuleFusion(nn.Module):
    """Pairwise capsules in, a fixed number of summary capsules out."""
    def __init__(self, input_dim, capsule_dim=128, num_capsules=8, heads=4,
                 num_summary=4, preserve_temporal=False, window_size=32,
                 binder_iters=3, binder_use_gru=False):
        super().__init__()
        self.num_summary = num_summary
        self.pairwise_capsule_encoder = PairwiseCrossCapsuleEncoder(
            input_dim, capsule_dim, num_capsules, heads,
            preserve_temporal=preserve_temporal, window_size=window_size,
        )
        self.set_aggregator = CompetitiveSetBinder(
            capsule_dim=capsule_dim, num_latents=num_summary,
            iters=binder_iters, use_gru=binder_use_gru,
        )
        # Unused in forward: the decoders consume the capsules directly. Kept
        # so that checkpoints trained for the paper load with strict=True.
        self.caps_to_input_proj = nn.Linear(capsule_dim, input_dim)

    def forward(self, sensor_emb, joint_emb):
        capsules = self.pairwise_capsule_encoder(sensor_emb, joint_emb)
        summary_caps = self.set_aggregator(capsules)
        return capsules, summary_caps


class TransformerCapsuleDecoder(nn.Module):
    """Reconstructs one modality from the other, conditioned on the capsules."""
    def __init__(self, input_dim, output_dim, heads=4, layers=2):
        super().__init__()
        self.token_type_embedding = TokenTypeEmbedding(input_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=input_dim,
            nhead=heads,
            dim_feedforward=input_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=layers)
        self.out_proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim)
        )

    def forward(self, x, capsules, token_type="sensor"):
        x = self.token_type_embedding(x, token_type)
        other = "joint" if token_type == "sensor" else "sensor"
        capsules = self.token_type_embedding(capsules, other)
        decoded = self.decoder(x, capsules)
        return self.out_proj(decoded)


def capsule_diversity_loss(capsules, lambda_reg=1e-3):
    """Off-diagonal cosine penalty keeping the summary capsules distinct."""
    normed = F.normalize(capsules, dim=-1)
    sim = torch.matmul(normed, normed.transpose(-1, -2))
    eye = torch.eye(capsules.size(1), device=capsules.device)
    sim = sim - eye.unsqueeze(0)
    divers = (sim ** 2).sum(dim=[1, 2]) / (capsules.size(1) * (capsules.size(1) - 1))
    return lambda_reg * divers.mean()

class CapXModel(L.LightningModule):
    """
    Capsule-conditioned cross-user gesture model.

    Summary capsules built from a wearer's own reference windows condition the
    cross-modal reconstruction, so the action embedding only has to carry what
    the capsules do not already explain.
    """

    def __init__(self, sensor_dim=2, joint_dim=24, hidden_dim=128, window_size=32,
                 num_capsules=8, capsule_dim=128, num_classes=9,
                 num_summary=4, preserve_temporal=False, nhead=4,
                 binder_iters=3, binder_use_gru=False):
        super().__init__()
        self.sensor_dim = sensor_dim
        self.joint_dim = joint_dim
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.num_summary = num_summary
        self.preserve_temporal = preserve_temporal
        self.num_classes = num_classes
        self.binder_use_gru = binder_use_gru
        if hidden_dim % nhead != 0:          # keep the head count divisible
            nhead = max(1, min(nhead, hidden_dim))
            while hidden_dim % nhead != 0:
                nhead -= 1

        self.sensor_proj = nn.Linear(sensor_dim, hidden_dim)
        self.joint_proj = nn.Linear(joint_dim, hidden_dim)

        # nn.TransformerEncoder deep-copies the layer it is given, so the two
        # encoders are independent. The prototype itself stays an attribute only
        # so that checkpoints trained for the paper load with strict=True.
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True
        )
        self.sensor_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        self.joint_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

        self.pos_enc = PositionalEncoding(hidden_dim, max_len=window_size)

        self.fusion = CombinedCapsuleFusion(
            hidden_dim, capsule_dim=capsule_dim, num_capsules=num_capsules,
            heads=nhead, num_summary=num_summary,
            preserve_temporal=preserve_temporal, window_size=window_size,
            binder_iters=binder_iters, binder_use_gru=binder_use_gru,
        )

        self.sensor_decoder = TransformerCapsuleDecoder(
            hidden_dim, sensor_dim, heads=nhead)
        self.joint_decoder = TransformerCapsuleDecoder(
            hidden_dim, joint_dim, heads=nhead)

        self.action_embedding = nn.Sequential(
            nn.Linear(joint_dim * window_size, hidden_dim),
            nn.Dropout(0.1),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(0.1),
            nn.SiLU(),
            nn.Linear(hidden_dim, 64)
        )

        self.phase_block = nn.Sequential(
            nn.Linear(joint_dim * window_size, hidden_dim),
            nn.Dropout(0.1),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(0.1),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )


    def inference_with_capsules(self, sen_val, capsules, relative_rotation=None,
                                recon=False):
        """Read one window given a wearer's summary capsules.

        sen_val   : (B, window, sensor_dim)
        capsules  : (B, num_summary, capsule_dim)

        Returns ``(action_embedding (B, 64), phase (B, 2))``, and additionally
        the two cross-modal reconstructions when ``recon`` is set and the joint
        window is supplied -- which is what training needs and inference does
        not, since at inference only the sensor stream exists.
        """
        input_sensor_proj = self.sensor_proj(sen_val)
        input_sensor_proj = self.pos_enc(input_sensor_proj)
        input_sensor_embeddings = self.sensor_encoder(input_sensor_proj)

        input_joint_dec = self.joint_decoder(
            input_sensor_embeddings,
            capsules
        )

        sensor_feat = input_joint_dec.reshape(input_joint_dec.size(0), -1)
        action_embedding = self.action_embedding(sensor_feat)
        phase_variable = self.phase_block(sensor_feat)

        if recon and relative_rotation is not None:
            input_joint_proj = self.joint_proj(relative_rotation)
            input_joint_proj = self.pos_enc(input_joint_proj)
            input_joint_embeddings = self.joint_encoder(input_joint_proj)

            input_sensor_dec = self.sensor_decoder(
                input_joint_embeddings,
                capsules
            )
            return action_embedding, phase_variable, input_joint_dec, input_sensor_dec

        return action_embedding, phase_variable

    def get_capsules(self, sensor_set, joint_set, recon=False):
        """Summary capsules for one or more wearers' reference sets.

        sensor_set : (files, set_size, window, sensor_dim)
        joint_set  : (files, set_size, window, joint_dim)

        Returns ``summary_caps (files, num_summary, capsule_dim)``, plus the
        reference set's own reconstructions when ``recon`` is set.
        """
        bs, lss, ws, _ = sensor_set.shape

        sensor_proj = self.sensor_proj(sensor_set.reshape(bs * lss, ws, -1))
        sensor_proj = self.pos_enc(sensor_proj)
        sensor_embeddings = self.sensor_encoder(sensor_proj).reshape(bs, lss, ws, -1)

        joint_proj = self.joint_proj(joint_set.reshape(bs * lss, ws, -1))
        joint_proj = self.pos_enc(joint_proj)
        joint_embeddings = self.joint_encoder(joint_proj).reshape(bs, lss, ws, -1)

        capsules, summary_caps = self.fusion(sensor_embeddings, joint_embeddings)

        if not recon:
            return summary_caps

        n_sum = summary_caps.size(1)
        sensor_recon = self.sensor_decoder(
            joint_embeddings.reshape(bs * lss, ws, -1),
            summary_caps.unsqueeze(1).repeat(1, lss, 1, 1).reshape(bs * lss, n_sum, -1)
        ).reshape(bs, lss, ws, -1)

        joint_recon = self.joint_decoder(
            sensor_embeddings.reshape(bs * lss, ws, -1),
            summary_caps.unsqueeze(1).repeat(1, lss, 1, 1).reshape(bs * lss, n_sum, -1)
        ).reshape(bs, lss, ws, -1)

        return summary_caps, sensor_recon, joint_recon

    def set_paired_mode(self, align_weight: float = 0.0, align_mode="label",
                        phase_weight: float = 0.0,
                        neighbor_synthwearer: bool = False,
                        capsule_use_weight: float = 0.0,
                        capsule_use_margin: float = 0.9):
        """Enable the two-wearer training path.

        align_weight > 0 switches batches to 16+16 windows from two wearers so a
        cross-wearer term is structurally possible.

        align_mode: 'label' uses source class labels (positives are the same
        gesture performed by the OTHER wearer); 'neighbor' is label-free
        (positives are a temporally nearby window of the same recording).

        neighbor_synthwearer: render the neighbour positive as a different
        synthetic wearer and condition it on that wearer's own capsules, so the
        label-free stage is asked for cross-wearer comparability.

        capsule_use_weight: hinge keeping the capsule in use -- the same window
        conditioned on a foreign wearer's capsule must not land in the same
        place.
        """
        self.align_weight = float(align_weight)
        self.align_mode = align_mode
        self.neighbor_synthwearer = bool(neighbor_synthwearer)
        self.capsule_use_weight = float(capsule_use_weight)
        self.capsule_use_margin = float(capsule_use_margin)
        self.phase_weight = float(phase_weight)

    @staticmethod
    def _wearer_affine(n_files, device):
        """One random shift-or-scale per file, in min-max-normalized units,
        matching ``data_augmentation``: shift ~ U(0,1) per channel, or scale
        alpha ~ U(0.4,2.0) per channel about a random pivot in [0,1]."""
        use_scale = torch.rand(n_files, 1, 1, device=device) < 0.5
        shift = torch.rand(n_files, 1, 2, device=device)
        alpha = torch.rand(n_files, 1, 2, device=device) * 1.6 + 0.4
        pivot = torch.rand(n_files, 1, 2, device=device)
        return use_scale, shift, alpha, pivot

    @staticmethod
    def _apply_affine(x, fidx, prm):
        """x: (..., W, 2) with a leading batch dim; fidx: file id per row."""
        use_scale, shift, alpha, pivot = prm
        us, sh, al, pv = (t[fidx] for t in (use_scale, shift, alpha, pivot))
        while us.dim() < x.dim():
            us, sh, al, pv = (t.unsqueeze(1) for t in (us, sh, al, pv))
        scaled = pv + (x - pv) * al
        shifted = x + sh
        return torch.where(us, scaled, shifted)

    def _cross_wearer_alignment_loss(self, emb, labels, ref_index, tau=0.1):
        """Supervised contrastive loss where every comparison crosses wearers.

        Anchors are non-rest samples; positives are same-label samples of the
        OTHER wearer and the denominator holds only other-wearer samples.
        Same-wearer pairs are excluded on both sides because sliding windows
        overlap 31/32 and would let the loss win without crossing wearers.
        Uses source labels only; the target wearer stays unlabelled.
        """
        z = F.normalize(emb.reshape(emb.size(0), -1), dim=-1)
        sim = z @ z.T / tau
        cross = ref_index.unsqueeze(0) != ref_index.unsqueeze(1)
        same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
        pos = cross & same_label & (labels.unsqueeze(1) != 0)
        anchors = pos.any(dim=1)
        if not anchors.any():
            return emb.sum() * 0.0
        sim = sim - (~cross).float() * 1e9
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        per_anchor = (log_prob * pos.float()).sum(1) / pos.float().sum(1).clamp_min(1)
        return -per_anchor[anchors].mean()

    def _neighbor_alignment_loss(self, z1, z2, tau=0.1):
        """NT-Xent between a window and its neighbour view, reading no label."""
        z1 = F.normalize(z1.reshape(z1.size(0), -1), dim=-1)
        z2 = F.normalize(z2.reshape(z2.size(0), -1), dim=-1)
        z = torch.cat([z1, z2], 0)
        n = z1.size(0)
        sim = z @ z.T / tau
        sim.fill_diagonal_(-1e9)
        pos = torch.arange(2 * n, device=z.device)
        pos = torch.where(pos < n, pos + n, pos - n)
        return F.cross_entropy(sim, pos)

    def _paired_set_training_step(self, batch, batch_idx):
        """Two wearers per batch, each sample conditioned on its own wearer's
        capsules: reconstruction, the alignment term named by ``align_mode``,
        the capsule-use hinge, and the rest/gesture gate when it is enabled."""
        sen_val = batch["sensor"][:, :, :2].float()
        rel_rot = batch["relative_rotation"].float()
        ref_sensor = batch["ref_set_sensor"][..., :2].float()
        ref_joint = batch["ref_set_joint"].float()
        ref_index = batch["ref_index"].reshape(-1)
        n_files = ref_sensor.size(0)
        neighbor = getattr(self, "align_mode", "label") == "neighbor"

        summary_caps, sensor_recon, joint_recon = self.get_capsules(
            ref_sensor, ref_joint, recon=True)
        caps = summary_caps[ref_index].contiguous()

        # The label-free positive is a temporally nearby window. With
        # neighbor_synthwearer it is rendered as a different synthetic wearer
        # and conditioned on THAT wearer's capsules, which is what makes the
        # label-free stage ask for cross-wearer comparability.
        z_neighbor = None
        if neighbor and self.training and "sensor_neighbor" in batch:
            nbr = batch["sensor_neighbor"][:, :, :2].float()
            if getattr(self, "neighbor_synthwearer", False):
                prm = self._wearer_affine(n_files, sen_val.device)
                fidx = torch.arange(n_files, device=sen_val.device)
                nbr = self._apply_affine(nbr, ref_index, prm)
                caps_syn = self.get_capsules(
                    self._apply_affine(ref_sensor, fidx, prm), ref_joint,
                    recon=False)
                z_neighbor, _ = self.inference_with_capsules(
                    nbr, caps_syn[ref_index].contiguous())
            else:
                z_neighbor, _ = self.inference_with_capsules(nbr, caps)

        action_embedding, phase_variable, in_joint_dec, in_sensor_dec = \
            self.inference_with_capsules(sen_val, caps, rel_rot, recon=True)

        # Keep the capsule in use: the same window conditioned on a foreign
        # wearer's capsule must not land in the same place.
        l_capuse = sen_val.new_zeros(())
        w_capuse = getattr(self, "capsule_use_weight", 0.0)
        if self.training and w_capuse > 0 and n_files > 1:
            foreign = summary_caps[(ref_index + 1) % n_files].contiguous()
            z_foreign, _ = self.inference_with_capsules(sen_val, foreign)
            cos = F.cosine_similarity(action_embedding.flatten(1),
                                      z_foreign.flatten(1), dim=-1)
            l_capuse = F.relu(cos - self.capsule_use_margin).mean()

        l_input_sensor = F.mse_loss(in_sensor_dec, sen_val)
        l_input_joint = F.mse_loss(in_joint_dec, rel_rot)
        l_set_sensor = F.mse_loss(sensor_recon, ref_sensor)
        l_set_joint = F.mse_loss(joint_recon, ref_joint)
        l_capsule = capsule_diversity_loss(summary_caps)

        if neighbor:
            l_align = (self._neighbor_alignment_loss(action_embedding, z_neighbor)
                       if z_neighbor is not None else action_embedding.sum() * 0.0)
        else:
            l_align = self._cross_wearer_alignment_loss(
                action_embedding, batch["label"][:, -1].long(), ref_index)

        l_phase = sen_val.new_zeros(())
        phase_w = getattr(self, "phase_weight", 0.0)
        if phase_w > 0:
            last = batch["label"][:, -1].long()
            target = torch.stack([(last == 0).float(), (last != 0).float()], dim=1)
            l_phase = F.binary_cross_entropy(
                phase_variable.clamp(1e-6, 1 - 1e-6), target)

        total_loss = (l_input_sensor + l_input_joint
                      + l_set_sensor + l_set_joint + l_capsule * 10
                      + l_align * self.align_weight
                      + l_capuse * w_capuse
                      + l_phase * phase_w)

        self.log_dict({
            "train_loss": total_loss,
            "input_sensor_loss": l_input_sensor,
            "input_joint_loss": l_input_joint,
            "set_sensor_loss": l_set_sensor,
            "set_joint_loss": l_set_joint,
            "capsule_loss": l_capsule,
            "align_loss": l_align,
            "capsule_use_loss": l_capuse,
            "phase_loss": l_phase,
        })
        return total_loss

    def training_step(self, batch, batch_idx):
        return self._paired_set_training_step(batch, batch_idx)

    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        optimizer = torch.optim.AdamW(self.parameters(), lr=getattr(self, "base_lr", 2e-4))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=getattr(self, "lr_tmax", 100),
            eta_min=getattr(self, "lr_min", 6e-5))
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def build_model(num_summary=4, **kw):
    """The released architecture: hidden 32, `num_summary` summary capsules,
    temporal pairwise tokens, competitive binder with a GRU update.

    num_summary is the one architectural knob the paper sweeps; 4 is the
    released default.
    """
    args = dict(
        sensor_dim=2, joint_dim=JOINT_DIM, hidden_dim=32, window_size=32,
        num_capsules=8, capsule_dim=32, num_classes=9,
        num_summary=num_summary, preserve_temporal=True, nhead=4,
        binder_iters=3, binder_use_gru=True,
    )
    args.update(kw)
    return CapXModel(**args)
