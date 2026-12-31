"""Apply the experimental changes only to their exact upstream Git blobs.

Each tuple contains the path, Git IDs before and after, and line edits.
Ranges are one-based, half-open and refer to the unmodified file.
"""

import subprocess

EDITS = {
    "clavaddpm": [
        ("complex_pipeline.py",
         "8379cafb5e756ccf6b74b05267f91652a02175f7", "36846b6e235ec81b7f9970f83457b2503e6a5b8f", [
             (360, 360, '''    if os.environ.get("TIMEFIRST_CLAVA_TRAIN_ONLY") == "1":
        print("Clustering and training complete. Sampling is handled by the experiment runner.")
        raise SystemExit(0)

'''),
         ]),
        ("pipeline_modules.py",
         "bf7485463d8a9144d508d65b863122e979eff04f", "1ce9707009b63a2bbf23d3a07d7da8798f7fc2a4", [
             (212, 212, "    joint_num_matrix_p_index = sorted_child_num_data.shape[1]\n"),
             (216, 217, ""),
         ]),
    ],
    "rctgan": [
        ("rctgan/ctganpc/synthesizers/ctganpc.py",
         "fed59e595a757aa87b72a7a4c4dcc7cc29b187e7", "2b02c9500763ef4981cbf037a78a6b78945af366", [
             (954, 955, "        batches = []\n"),
             (957, 958, "                parent = pd.concat([parent, parent], ignore_index=True)\n"),
             (981, 986, "            batches.append(fakeact.detach().cpu().numpy())\n"),
             (987, 988, "        data = self._transformer.inverse_transform(np.concatenate(batches, axis=0)[:n_rows])\n"),
             (993, 998, "        return data.reset_index(drop=True)\n"),
             (1004, 1004, "\n"),
         ]),
        ("rctgan/tabular/base.py",
         "c834a1a479d1fdb29621bd63f65e6c3f8477a086", "6ae5e0f55ff26a1ee80b0727851f3bd0197bb4e9", [
             (241, 242, "                sampled = pd.concat([previous_rows, sampled], ignore_index=True)\n"),
         ]),
    ],
    "rdbdiff": [
        ("main.py",
         "0a0e100cef2289020bb0ae078661827f1246cd3c", "91aac09103f50d6495208d7cba3d37575ebac80b", [
             (24, 25, ""),
             (57, 57, 'parser.add_argument("--skip_eval", action="store_true")\n'),
             (372, 373, '''    sample_dir = "synthetic_data_real_structure"
    sample_seed = os.getenv("TIMEFIRST_RDBDIFF_SAMPLE_SEED")
    if sample_seed is not None:
        manual_seed(int(sample_seed))
        sample_dir += f"_s{sample_seed}"
    syn_data_dir = os.path.join(workspace_dir, sample_dir)
'''),
             (439, 439, '''if args.skip_eval:
    raise SystemExit(0)

from rdbdiff.third_party.clava_ddpm import gen_multi_report

'''),
         ]),
    ],
    "reldiff": [
        ("src/reldiff/data/dataset.py",
         "552446c0ade6443149e790a12785955e2a5f6c93", "849653ef4c4a66185bf9f1e5f2e858ad6480c8b1", [
             (110, 111, "            ).float()\n"),
         ]),
        ("src/reldiff/data/utils.py",
         "36c7aef747425f5fce3dfb5fdd32209a497cad42", "c4d48667308f64ee68bc78ea713aaba3cfabc090", [
             (420, 421, '        .str.partition(".")[2]\n'),
         ]),
    ],
    "rgcld": [
        ("src/relgdiff/generation/autoencoder.py",
         "31c0e3ec2db4d0c757426c212bc450d132d1851d", "cc48d0926804178281fb73bb0cd01c5b17357cbb", [
             (127, 128, "        optimizer, mode=\"min\", factor=0.95, patience=10\n"),
         ]),
        ("src/relgdiff/generation/diffusion.py",
         "af30ac2b7ae42b2c3bf1f494b00f2b4f045d2b0c", "a414b2fb9d2f9e107fc0080f527e0233ed49d41a", [
             (99, 100, "        optimizer, mode=\"min\", factor=0.9, patience=20\n"),
         ]),
    ],
}


def blob_id(data):
    return subprocess.check_output(["git", "hash-object", "--stdin"], input=data).decode().strip()


def adapt(model, repo, check_only=False):
    updates = {}
    for name, before, after, edits in EDITS.get(model, []):
        path = repo / name
        content = path.read_bytes()
        actual = blob_id(content)
        if actual == after:
            continue
        if actual != before or check_only:
            raise ValueError(f"Unexpected contents in {path} ({actual})")
        lines = content.splitlines(keepends=True)
        for start, stop, insertion in reversed(edits):
            lines[start - 1:stop - 1] = [insertion.encode()]
        updated = b"".join(lines)
        if blob_id(updated) != after:
            raise ValueError(f"Patch verification failed for {path}")
        updates[path] = updated
    for path, updated in updates.items():
        path.write_bytes(updated)
