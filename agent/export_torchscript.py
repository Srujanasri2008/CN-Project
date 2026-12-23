import argparse
import os
import torch
from agent.policy import SgMarlActor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="agent/checkpoints/sgmarl_single.pt")
    parser.add_argument("--output", default="agent/checkpoints/sgmarl_actor_ts.pt")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt.get("config", {})
    m_cfg = cfg.get("model", {})
    node_dim = int(m_cfg.get("node_feat_dim", 12))
    edge_dim = int(m_cfg.get("edge_feat_dim", 5))

    actor = SgMarlActor(
        node_feat_dim=node_dim,
        edge_feat_dim=edge_dim,
        hidden_dim=int(m_cfg.get("hidden_dim", 64)),
        heads=int(m_cfg.get("heads", 4)),
        dropout=0.0,
    )
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    # Dummy graph inputs matching build_graph_inputs shapes for tracing into LibTorch
    n_nodes = int(cfg.get("n_uavs", 10)) + 2
    node_x = torch.randn(n_nodes, node_dim, dtype=torch.float32)
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 0, 0, 2]], dtype=torch.long)
    edge_attr = torch.rand(edge_index.shape[1], edge_dim, dtype=torch.float32)
    n_cand = n_nodes - 1
    cand_src = torch.zeros(n_cand, dtype=torch.long)
    cand_dst = torch.arange(1, n_nodes, dtype=torch.long)
    cand_edge_feat = torch.rand(n_cand, edge_dim, dtype=torch.float32)
    cand_mask = torch.ones(n_cand, dtype=torch.bool)
    cand_mask[2:] = False

    example_inputs = (node_x, edge_index, edge_attr, cand_src, cand_dst, cand_edge_feat, cand_mask)

    with torch.no_grad():
        ref_out = actor(*example_inputs)
        traced = torch.jit.trace(actor, example_inputs, check_trace=False)
        traced.eval()
        ts_out = traced(*example_inputs)

    max_diff = float((ref_out - ts_out).abs().max().item())
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    traced.save(args.output)
    print(f"[EXPORTED] Traced TorchScript actor -> {args.output} (max_diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
