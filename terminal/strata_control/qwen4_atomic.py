"""Published two-shard Qwen4 Uncensored GGUF builds. Each quant carries its own PLE shard."""

REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
REVISION = "220263cd4e7087d6f95292b1facd6445b2326a07"

# Quant, first shard bytes and digest, second shard bytes and digest.
SHARDS = {
    "IQ2_XXS": (11_619_170_592, "939428dc41eecfbc28140bf0890d91b1d0d8ef59f7c153491ec0048e85521fc8",
                 11_520_258_240, "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089"),
    "IQ2_XS": (12_709_689_632, "c64444d6549f81d9674738cbde2f65433dc4fa8e84e9c8f7f8ac1e0a5698eee8",
                11_520_258_240, "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089"),
    "IQ3_S": (19_568_091_424, "01b51176e0db57c35c32a3c4b82f7119fb02a32f7a0f81fdfc7ff222693cb75f",
               11_520_258_240, "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089"),
    "IQ4_XS": (22_629_933_344, "e7b03195f657e6e226fc2357efa631821794abc744bbbef049685f58c892cf47",
                12_800_286_912, "e9fc67c0527a3c4f3e38f58da39378a276bd32f9b4583968964c75e45ac0b1f4"),
    "Q4_K_M": (24_496_398_624, "783b5d4598a9ee4f171f9a5d72396ec992c4f76d076c804d22f149a438d9aace",
                14_080_315_584, "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651"),
    "Q5_K_M": (28_292_243_744, "a4effbc40df252e5b791c9859044112175c0686d66107e927ba870f9de7b7d27",
                15_360_344_256, "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"),
    "Q6_K": (32_381_690_144, "13f19f2dbdaba7670647ff5694bc2d2ffe31a900cc7cf32595bb16d05a7f66bd",
              21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
    "Q8_0": (38_232_744_224, "dc98531bed31b3c1f89fa92e7efd883c13f53eab590409213b9f59ac1355440e",
              21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
}
BUILDS = tuple("AD-Uncensored-" + quant for quant in SHARDS)


# Local v6 pairs at c2fc3f679f1b67e461fb304a25985f73804dfbf5 have the same GGUF layout and identical second shards.
V6_SHA256 = {
    "IQ2_XXS": "826c0e808837462bef133e96af5e3d32d36ad73d2b55aa73287af796e2ae1597",
    "IQ2_XS": "ea8aebb0039f5473b6c36191a45b71465df6c14935201aea24a77a38cac508ba",
    "IQ3_S": "62aff77b4b3e26b23c6e1e50c3e9eb6f185585a4b9d5f2361789377de966d0dc",
    "IQ4_XS": "75b95aff33b71cbe5d90eb971aa3e98864f77eb46bb27321ff096f10f5f51135",
    "Q4_K_M": "0348b2cef11d8364a3c24da4ff85bcedda56e1d2bf32a8c6920f3045b107eb82",
    "Q5_K_M": "59f5ab174851114b90f556ecd40520cbaa04dd2053b5c89bf5bdc78f9cff57bc",
    "Q6_K": "1567876b00be7705c993669d9df6244cf72d26de0f6803975e30d577c119768b",
    "Q8_0": "66e3792b6bfccd284bc29cf8d59f436e01962caef4c3bb77940f2a4e09c14e98",
}


def rows():
    for quant, (first_size, first_sha, second_size, second_sha) in SHARDS.items():
        name = "Qwen4-35B-A3B-Uncensored-" + ("" if quant == "Q8_0" else "AD-") + quant
        first = name + "-00001-of-00002.gguf"
        yield "AD-Uncensored-" + quant, {
            "title": f"AD-Uncensored-{quant} (AtomicChat GGUF)",
            "hint": f"AtomicChat's uncensored {quant} GGUF",
            "repo": REPO, "revision": REVISION, "remote": first,
            "shard1": (first, first_size, first_sha), "local_shas": {"shard1": (V6_SHA256[quant],)},
            "shard2": (name + "-00002-of-00002.gguf", second_size, second_sha),
            **({"ple_q5_1_bytes": 15_360_344_256} if quant == "IQ4_XS" else {}),
            "backends": ("cuda",), "mtp_in_file": True, "top1": None, "kl": None,
            # Estimated space for the prepared trunk, pack and draft runtime.
            "extra_gb": round(first_size / 1e9 + 3, 1),
            "vram_min_gib": round(first_size / 2**30 + 4, 1),
        }
