import functools
from pyexpat import features
import torch
from torch.nn import init

"""
# --------------------------------------------
# select the network of G, D and F
# --------------------------------------------
"""


# --------------------------------------------
# Generator, netG, G
# --------------------------------------------
def define_G(opt):
    opt_net = opt["netG"]
    net_type = opt_net["net_type"]

    # ----------------------------------------
    # denoising task
    # ----------------------------------------

    # ----------------------------------------
    # DnCNN
    # ----------------------------------------
    if net_type == "dncnn":
        from models.network_dncnn import DnCNN as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],  # total number of conv layers
            act_mode=opt_net["act_mode"],
        )

    # ----------------------------------------
    # Flexible DnCNN
    # ----------------------------------------
    elif net_type == "fdncnn":
        from models.network_dncnn import FDnCNN as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],  # total number of conv layers
            act_mode=opt_net["act_mode"],
        )

    # ----------------------------------------
    # FFDNet
    # ----------------------------------------
    elif net_type == "ffdnet":
        from models.network_ffdnet import FFDNet as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            act_mode=opt_net["act_mode"],
        )

    # ----------------------------------------
    # others
    # ----------------------------------------

    # ----------------------------------------
    # super-resolution task
    # ----------------------------------------

    # ----------------------------------------
    # SRMD
    # ----------------------------------------
    elif net_type == "srmd":
        from models.network_srmd import SRMD as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            upscale=opt_net["scale"],
            act_mode=opt_net["act_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # super-resolver prior of DPSR
    # ----------------------------------------
    elif net_type == "dpsr":
        from models.network_dpsr import MSRResNet_prior as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            upscale=opt_net["scale"],
            act_mode=opt_net["act_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # modified SRResNet v0.0
    # ----------------------------------------
    elif net_type == "msrresnet0":
        from models.network_msrresnet import MSRResNet0 as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            upscale=opt_net["scale"],
            act_mode=opt_net["act_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # modified SRResNet v0.1
    # ----------------------------------------
    elif net_type == "msrresnet1":
        from models.network_msrresnet import MSRResNet1 as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            upscale=opt_net["scale"],
            act_mode=opt_net["act_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # RRDB
    # ----------------------------------------
    elif net_type == "rrdb":  # RRDB
        from models.network_rrdb import RRDB as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            gc=opt_net["gc"],
            upscale=opt_net["scale"],
            act_mode=opt_net["act_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # RRDBNet
    # ----------------------------------------
    elif net_type == "rrdbnet":  # RRDBNet
        from models.network_rrdbnet import RRDBNet as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nf=opt_net["nf"],
            nb=opt_net["nb"],
            gc=opt_net["gc"],
            sf=opt_net["scale"],
        )

    # ----------------------------------------
    # IMDB
    # ----------------------------------------
    elif net_type == "imdn":  # IMDB
        from models.network_imdn import IMDN as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            upscale=opt_net["scale"],
            act_mode=opt_net["act_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # USRNet
    # ----------------------------------------
    elif net_type == "usrnet":  # USRNet
        from models.network_usrnet import USRNet as net

        netG = net(
            n_iter=opt_net["n_iter"],
            h_nc=opt_net["h_nc"],
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            act_mode=opt_net["act_mode"],
            downsample_mode=opt_net["downsample_mode"],
            upsample_mode=opt_net["upsample_mode"],
        )

    # ----------------------------------------
    # Deep Residual U-Net (drunet)
    # ----------------------------------------
    elif net_type == "drunet":
        from models.network_unet import UNetRes as net

        netG = net(
            in_nc=opt_net["in_nc"],
            out_nc=opt_net["out_nc"],
            nc=opt_net["nc"],
            nb=opt_net["nb"],
            act_mode=opt_net["act_mode"],
            downsample_mode=opt_net["downsample_mode"],
            upsample_mode=opt_net["upsample_mode"],
            bias=opt_net["bias"],
        )

    # ----------------------------------------
    # SwinIR
    # ----------------------------------------
    elif net_type == "swinir":
        from models.network_swinir import SwinIR as net

        netG = net(
            upscale=opt_net["upscale"],
            in_chans=opt_net["in_chans"],
            img_size=opt_net["img_size"],
            window_size=opt_net["window_size"],
            img_range=opt_net["img_range"],
            depths=opt_net["depths"],
            embed_dim=opt_net["embed_dim"],
            num_heads=opt_net["num_heads"],
            mlp_ratio=opt_net["mlp_ratio"],
            upsampler=opt_net["upsampler"],
            resi_connection=opt_net["resi_connection"],
        )

    # ----------------------------------------
    # VRT
    # ----------------------------------------
    elif net_type == "vrt":
        from models.network_vrt import VRT as net

        netG = net(
            upscale=opt_net["upscale"],
            img_size=opt_net["img_size"],
            window_size=opt_net["window_size"],
            depths=opt_net["depths"],
            indep_reconsts=opt_net["indep_reconsts"],
            embed_dims=opt_net["embed_dims"],
            num_heads=opt_net["num_heads"],
            spynet_path=opt_net["spynet_path"],
            pa_frames=opt_net["pa_frames"],
            deformable_groups=opt_net["deformable_groups"],
            nonblind_denoising=opt_net["nonblind_denoising"],
            use_checkpoint_attn=opt_net["use_checkpoint_attn"],
            use_checkpoint_ffn=opt_net["use_checkpoint_ffn"],
            no_checkpoint_attn_blocks=opt_net["no_checkpoint_attn_blocks"],
            no_checkpoint_ffn_blocks=opt_net["no_checkpoint_ffn_blocks"],
        )

        # ----------------------------------------
        # RVRT
        # ----------------------------------------
    elif net_type == "rvrt":
        from models.network_rvrt import RVRT as net

        netG = net(
            upscale=opt_net["upscale"],
            clip_size=opt_net["clip_size"],
            img_size=opt_net["img_size"],
            window_size=opt_net["window_size"],
            num_blocks=opt_net["num_blocks"],
            depths=opt_net["depths"],
            embed_dims=opt_net["embed_dims"],
            num_heads=opt_net["num_heads"],
            inputconv_groups=opt_net["inputconv_groups"],
            spynet_path=opt_net["spynet_path"],
            deformable_groups=opt_net["deformable_groups"],
            attention_heads=opt_net["attention_heads"],
            attention_window=opt_net["attention_window"],
            nonblind_denoising=opt_net["nonblind_denoising"],
            use_checkpoint_attn=opt_net["use_checkpoint_attn"],
            use_checkpoint_ffn=opt_net["use_checkpoint_ffn"],
            no_checkpoint_attn_blocks=opt_net["no_checkpoint_attn_blocks"],
            no_checkpoint_ffn_blocks=opt_net["no_checkpoint_ffn_blocks"],
            cpu_cache_length=opt_net["cpu_cache_length"],
        )

    # ----------------------------------------
    # BasicVSR++ 2-vs-4-branch study (VSR/src/vsr/research_models/basicvsrpp_ablation.py)
    # ----------------------------------------
    elif net_type == "basicvsrpp_abl":
        from vsr.research_models.basicvsrpp_ablation import DEFAULT_BRANCHES, BasicVSRPPAblation

        netG = BasicVSRPPAblation(
            mid_channels=opt_net.get("mid_channels", 64),
            num_blocks=opt_net.get("num_blocks", 7),
            max_residue_magnitude=opt_net.get("max_residue_magnitude", 10),
            spynet_path=opt_net.get("spynet_path", None),
            cpu_cache_length=opt_net.get("cpu_cache_length", 100),
            branches=opt_net.get("branches", list(DEFAULT_BRANCHES)),
            align=opt_net.get("align", "bilinear"),
            snap_grad=opt_net.get("snap_grad", "mask_only"),
            snap_posenc_freqs=opt_net.get("snap_posenc_freqs", 2),
            snap_frac_hidden=opt_net.get("snap_frac_hidden", 16),
            flow_refine=opt_net.get("flow_refine", "none"),
            flow_fit=opt_net.get("flow_fit", "midpoint"),
            head_input=opt_net.get("head_input", "all"),
        )

    # ----------------------------------------
    # others
    # ----------------------------------------
    elif net_type == "stvsr":
        from vsr.research_models.stvsr_model import STVSRNet

        netG = STVSRNet(
            build_reference=opt_net.get("build_reference", False),
            mid_channels=opt_net.get("mid_channels", 256),
            encoder_type=opt_net.get("encoder_type", "rvrt"),
            encoder_kwargs=opt_net.get("encoder_kwargs", None),
            is_low_res_input=opt_net.get("is_low_res_input", True),
            prior_nc=opt_net.get("prior_nc", None),
            prior_nb=opt_net.get("prior_nb", 2),
            prior_type=opt_net.get("prior_type", "resunet"),
            prior_mamba_depth=opt_net.get("prior_mamba_depth", 6),
            prior_mamba_expansion=opt_net.get("prior_mamba_expansion", 2),
            prior_mamba_groups=opt_net.get("prior_mamba_groups", 4),
            prior_mamba_d_state=opt_net.get("prior_mamba_d_state", 4),
            prior_mamba_use_texture=opt_net.get("prior_mamba_use_texture", False),
            prior_mamba_use_ssd=opt_net.get("prior_mamba_use_ssd", False),
            prior_mamba_width=opt_net.get("prior_mamba_width", None),
            prior_mamba_use_checkpoint=opt_net.get("prior_mamba_use_checkpoint", False),
            splat_window_size=opt_net.get("splat_window_size", 1),
            fusion_softmax=opt_net.get("fusion_softmax", False),
            residual_output=opt_net.get("residual_output", False),
            virtual_flow_refine_mode=opt_net.get("virtual_flow_refine_mode", "cross"),
            sf=opt_net.get("sf", 4),
            tsf=opt_net.get("tsf", 2),
            ag_guidance_mode=opt_net.get("ag_guidance_mode", "occlusion"),
            refine_flows=opt_net.get("refine_flows", False),
            n_flows_per_frame=opt_net.get("n_flows_per_frame", 1),
            refine_features=opt_net.get("refine_features", False),
            refine_guidance_mode=opt_net.get("refine_guidance_mode", "occlusion"),
            flow_refiner_arch=opt_net.get("flow_refiner_arch", "basic"),
            learned_surrogate_blend=opt_net.get("learned_surrogate_blend", False),
            interp_flow_mode=opt_net.get("interp_flow_mode", "quadratic"),
            unified_prior_adapter=opt_net.get("unified_prior_adapter", True),
            # Retired with the single-decode-path refactor: the splat weight comes from
            # the trajectory's own visibility path, so STVSRNet only accepts False. The
            # default has to be False here too, or a config that never mentioned the key
            # would fail to build.
            use_anti_ghost=opt_net.get("use_anti_ghost", False),
            ag_photometric_cue=opt_net.get("ag_photometric_cue", False),
            ag_source_select=opt_net.get("ag_source_select", False),
            window_motion_mode=opt_net.get("window_motion_mode", "compose"),
            ag_shared_cues=opt_net.get("ag_shared_cues", True),
            ag_accretion_deletion=opt_net.get("ag_accretion_deletion", False),
            bspline_features=opt_net.get("bspline_features", 64),
            bspline_order=opt_net.get("bspline_order", 3),
            bspline_flow_scale=opt_net.get("bspline_flow_scale", 20.0),
            bspline_confidence_splat=opt_net.get("bspline_confidence_splat", False),
            bspline_flow_anchor=opt_net.get("bspline_flow_anchor", True),
            bspline_stem=opt_net.get("bspline_stem", "resunet"),
            bspline_stem_nc=opt_net.get("bspline_stem_nc", [16, 16, 16, 16]),
            bspline_stem_nb=opt_net.get("bspline_stem_nb", 1),
            bspline_stem_out=opt_net.get("bspline_stem_out", 64),
            bspline_zero_init=opt_net.get("bspline_zero_init", False),
            vis_traj_shared_coefficients=opt_net.get("vis_traj_shared_coefficients", True),
            traj_direct_coefficients=opt_net.get("traj_direct_coefficients", False),
            vis_basis=opt_net.get("vis_basis", "bspline"),
            flow_scale_enabled=opt_net.get("flow_scale_enabled", True),
            vis_direct_coefficients=opt_net.get("vis_direct_coefficients", False),
            bspline_window_coupling=opt_net.get("bspline_window_coupling", False),
            bspline_coupling_hidden=opt_net.get("bspline_coupling_hidden", 64),
            fill_holes=opt_net.get("fill_holes", True),
            focus_blur=opt_net.get("focus_blur", True),
            # Cap on the scale the splat targets; the rest is a bilinear resize. null
            # (default) splats straight to the requested grid, as before. Set to 4 to keep
            # the fill blur and splat coverage in the regime the prior was trained on when
            # evaluating above the training scale range.
            max_splat_sf=opt_net.get("max_splat_sf", None),
            # Caps the whole splat+prior pipeline instead of just the splat, resizing the
            # decoded RGB. Keeps every learned component on its trained geometry, but
            # synthesises nothing above the cap -- a diagnostic floor, not arbitrary-scale SR.
            max_decode_sf=opt_net.get("max_decode_sf", None),
            decode_resize_mode=opt_net.get("decode_resize_mode", "bicubic"),
            coverage_to_prior=opt_net.get("coverage_to_prior", False),
            per_window_frame_z=opt_net.get("per_window_frame_z", False),
            # Output frames sharing one splat + prior call. 0 (default) = one call per
            # frame, the original code path. k >= 1 = up to k frames per call, -1 = all.
            # Speed/memory only: numerically equivalent at every setting.
            decode_chunk=opt_net.get("decode_chunk", 0),
            # Eval-time override. Validation decodes a whole clip at the full frame
            # (batch 1), ~4.7x the per-call footprint of a training chunk at the same
            # k, so a training value of -1 OOMs at the first checkpoint_test.
            decode_chunk_eval=opt_net.get("decode_chunk_eval", None),
            # Rebuttal ablations (E1 / E4); defaults leave the flagship unchanged.
            fusion_strategy=opt_net.get("fusion_strategy", "direct"),
            trajectory_override=opt_net.get("trajectory_override", None),
            **({"keyframe_partner_gate": opt_net["keyframe_partner_gate"]}
               if "keyframe_partner_gate" in opt_net else {}),
            **({"bspline_pair_input": opt_net["bspline_pair_input"]}
               if "bspline_pair_input" in opt_net else {}),
            **({"bspline_signed_time": opt_net["bspline_signed_time"]}
               if "bspline_signed_time" in opt_net else {}),
            # Merged landing (VSR branch merged-landing, parameter-free, off by default). Passed only when present,
            # so configs without them still build against VSR checkouts that predate the options.
            **{k: opt_net[k] for k in ("merge_landing", "merge_conf", "merge_fb_sigma", "merge_ds_radius",
                                       "merge_ds_temperature", "merge_refine_match", "merge_refine_conf",
                                       "merge_refine_sigma", "refine_flow_to_traj", "vis_pair_input",
                                       "merge_conf_trainable", "merge_learn_temp", "merge_match_features",
                                       "merge_match_head", "merge_score_norm", "merge_conf_mode", "merge_symmetric",
                                       "merge_match_xattn", "merge_match_xattn_width",
                                       "merge_match_xattn_radius", "src_upsample", "src_upsample_head",
                                       "src_upsample_spread_init", "src_upsample_weight_div4", "route_candidates", "route_bestofk",
                                       "route_neigh_dist", "route_margin", "route_temp_start", "route_temp_end",
                                       "route_gumbel", "route_softmin_gamma", "route_bestofk_weight", "route_explore_frac",
                                       "route_bestofk_checkpoint",
                                       "splat_groups", "mid_anchor", "mid_anchor_steps", "mid_anchor_width",
                                       "mid_anchor_eps", "rvrt_flow_refine") if k in opt_net},
        )
    elif net_type == "bfstvsr":
        # BF-STVSR (CVPR 2025) trained from scratch inside KAIR. Built via the VSR
        # external wrapper, which imports the vendored repo in-process (needs the
        # DCNv2 CUDA extension + cupy softsplat). We RETURN EARLY to skip
        # init_weights below: LunaTokis uses SIREN-specific init and a seeded,
        # frozen RAFT teacher that generic re-init would destroy.
        from vsr.research_models.external.bfstvsr import load_bfstvsr_trainable

        return load_bfstvsr_trainable(
            sf=opt_net.get("sf", 4),
            tsf=opt_net.get("tsf", 8),
            flow_iters=opt_net.get("flow_iters", 12),
            t_chunk=opt_net.get("t_chunk", 0),
            checkpoint_path=opt_net.get("raft_seed_checkpoint", None),
            bfstvsr_root=opt_net.get("bfstvsr_root", None),
        )
    else:
        raise NotImplementedError("netG [{:s}] is not found.".format(net_type))

    # ----------------------------------------
    # initialize weights
    # ----------------------------------------
    if opt["is_train"]:
        init_weights(
            netG, init_type=opt_net["init_type"], init_bn_type=opt_net["init_bn_type"], gain=opt_net["init_gain"]
        )

    return netG


# --------------------------------------------
# Discriminator, netD, D
# --------------------------------------------
def define_D(opt):
    opt_net = opt["netD"]
    net_type = opt_net["net_type"]

    # ----------------------------------------
    # discriminator_vgg_96
    # ----------------------------------------
    if net_type == "discriminator_vgg_96":
        from models.network_discriminator import Discriminator_VGG_96 as discriminator

        netD = discriminator(in_nc=opt_net["in_nc"], base_nc=opt_net["base_nc"], ac_type=opt_net["act_mode"])

    # ----------------------------------------
    # discriminator_vgg_128
    # ----------------------------------------
    elif net_type == "discriminator_vgg_128":
        from models.network_discriminator import Discriminator_VGG_128 as discriminator

        netD = discriminator(in_nc=opt_net["in_nc"], base_nc=opt_net["base_nc"], ac_type=opt_net["act_mode"])

    # ----------------------------------------
    # discriminator_vgg_192
    # ----------------------------------------
    elif net_type == "discriminator_vgg_192":
        from models.network_discriminator import Discriminator_VGG_192 as discriminator

        netD = discriminator(in_nc=opt_net["in_nc"], base_nc=opt_net["base_nc"], ac_type=opt_net["act_mode"])

    # ----------------------------------------
    # discriminator_vgg_128_SN
    # ----------------------------------------
    elif net_type == "discriminator_vgg_128_SN":
        from models.network_discriminator import Discriminator_VGG_128_SN as discriminator

        netD = discriminator()

    elif net_type == "discriminator_patchgan":
        from models.network_discriminator import Discriminator_PatchGAN as discriminator

        netD = discriminator(
            input_nc=opt_net["in_nc"],
            ndf=opt_net["base_nc"],
            n_layers=opt_net["n_layers"],
            norm_type=opt_net["norm_type"],
        )

    elif net_type == "discriminator_unet":
        from models.network_discriminator import Discriminator_UNet as discriminator

        netD = discriminator(input_nc=opt_net["in_nc"], ndf=opt_net["base_nc"])

    else:
        raise NotImplementedError("netD [{:s}] is not found.".format(net_type))

    # ----------------------------------------
    # initialize weights
    # ----------------------------------------
    init_weights(netD, init_type=opt_net["init_type"], init_bn_type=opt_net["init_bn_type"], gain=opt_net["init_gain"])

    return netD


# --------------------------------------------
# VGGfeature, netF, F
# --------------------------------------------
def define_F(opt, use_bn=False):
    device = torch.device("cuda" if opt["gpu_ids"] else "cpu")
    from models.network_feature import VGGFeatureExtractor

    # pytorch pretrained VGG19-54, before ReLU.
    if use_bn:
        feature_layer = 49
    else:
        feature_layer = 34
    netF = VGGFeatureExtractor(feature_layer=feature_layer, use_bn=use_bn, use_input_norm=True, device=device)
    netF.eval()  # No need to train, but need BP to input
    return netF


"""
# --------------------------------------------
# weights initialization
# --------------------------------------------
"""


def init_weights(net, init_type="xavier_uniform", init_bn_type="uniform", gain=1):
    """
    # Kai Zhang, https://github.com/cszn/KAIR
    #
    # Args:
    #   init_type:
    #       default, none: pass init_weights
    #       normal; normal; xavier_normal; xavier_uniform;
    #       kaiming_normal; kaiming_uniform; orthogonal
    #   init_bn_type:
    #       uniform; constant
    #   gain:
    #       0.2
    """

    def init_fn(m, init_type="xavier_uniform", init_bn_type="uniform", gain=1):
        classname = m.__class__.__name__

        if classname.find("Conv") != -1 or classname.find("Linear") != -1:

            if init_type == "normal":
                init.normal_(m.weight.data, 0, 0.1)
                m.weight.data.clamp_(-1, 1).mul_(gain)

            elif init_type == "uniform":
                init.uniform_(m.weight.data, -0.2, 0.2)
                m.weight.data.mul_(gain)

            elif init_type == "xavier_normal":
                init.xavier_normal_(m.weight.data, gain=gain)
                m.weight.data.clamp_(-1, 1)

            elif init_type == "xavier_uniform":
                init.xavier_uniform_(m.weight.data, gain=gain)

            elif init_type == "kaiming_normal":
                init.kaiming_normal_(m.weight.data, a=0, mode="fan_in", nonlinearity="relu")
                m.weight.data.clamp_(-1, 1).mul_(gain)

            elif init_type == "kaiming_uniform":
                init.kaiming_uniform_(m.weight.data, a=0, mode="fan_in", nonlinearity="relu")
                m.weight.data.mul_(gain)

            elif init_type == "orthogonal":
                init.orthogonal_(m.weight.data, gain=gain)

            else:
                raise NotImplementedError("Initialization method [{:s}] is not implemented".format(init_type))

            if m.bias is not None:
                m.bias.data.zero_()

        elif classname.find("BatchNorm2d") != -1:

            if init_bn_type == "uniform":  # preferred
                if m.affine:
                    init.uniform_(m.weight.data, 0.1, 1.0)
                    init.constant_(m.bias.data, 0.0)
            elif init_bn_type == "constant":
                if m.affine:
                    init.constant_(m.weight.data, 1.0)
                    init.constant_(m.bias.data, 0.0)
            else:
                raise NotImplementedError("Initialization method [{:s}] is not implemented".format(init_bn_type))

    if init_type not in ["default", "none"]:
        print("Initialization method [{:s} + {:s}], gain is [{:.2f}]".format(init_type, init_bn_type, gain))
        fn = functools.partial(init_fn, init_type=init_type, init_bn_type=init_bn_type, gain=gain)
        net.apply(fn)
    else:
        print("Pass this initialization! Initialization was done during network definition!")
