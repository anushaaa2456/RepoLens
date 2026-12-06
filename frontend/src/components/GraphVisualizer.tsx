import React, { useMemo, useState } from 'react';
import { GitBranch, Sparkles } from 'lucide-react';
import { RepoGraphPayload } from '../api/client';
import { LittleSproutIcon } from './WhimsyIcons';

const EDGE_COLORS: Record<string, string> = {
  calls: '#1f883d',
  imports: '#0969da',
  inherits: '#9a6700',
  tests: '#1a7f37',
};

export const GraphVisualizer: React.FC<{
  graph: RepoGraphPayload;
  onExplainSymbol: (symbol: string) => void;
}> = ({ graph, onExplainSymbol }) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [edgeFilter, setEdgeFilter] = useState<string>('all');

  const filteredEdges = useMemo(
    () =>
      edgeFilter === 'all'
        ? graph.edges.slice(0, 60)
        : graph.edges.filter((e) => e.edge_type === edgeFilter).slice(0, 60),
    [graph.edges, edgeFilter]
  );

  const visibleNodes = useMemo(() => {
    const usedIds = new Set<string>();
    filteredEdges.forEach((e) => {
      usedIds.add(e.source);
      usedIds.add(e.target);
    });
    const list = graph.nodes.filter((n) => usedIds.has(n.id)).slice(0, 32);
    const total = Math.max(1, list.length);
    const cx = 380;
    const cy = 220;
    return list.map((node, idx) => {
      const angle = (2 * Math.PI * idx) / total;
      const radius = node.kind === 'external' ? 175 : node.kind === 'file' ? 145 : 105;
      return {
        ...node,
        x: Math.round(cx + radius * Math.cos(angle)),
        y: Math.round(cy + radius * Math.sin(angle)),
      };
    });
  }, [graph.nodes, filteredEdges]);

  const nodePos = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    visibleNodes.forEach((n) => map.set(n.id, { x: n.x, y: n.y }));
    return map;
  }, [visibleNodes]);

  const activeNode = useMemo(
    () => visibleNodes.find((n) => n.id === selectedNodeId) ?? visibleNodes[0] ?? null,
    [visibleNodes, selectedNodeId]
  );

  const connectedEdges = useMemo(() => {
    if (!activeNode) return [];
    return filteredEdges.filter((e) => e.source === activeNode.id || e.target === activeNode.id);
  }, [filteredEdges, activeNode]);

  if (graph.edges.length === 0) {
    return (
      <div className="rounded-xl border border-[#d1d9e0] bg-[#f6f8fa] p-10 text-center text-sm text-[#59636e]">
        No code relationships found for this repository yet.
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <div className="lg:col-span-8 rounded-xl border border-[#d1d9e0] bg-white p-4 space-y-3 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#1f2328]">
            <LittleSproutIcon className="w-4 h-4" />
            <GitBranch className="w-3.5 h-3.5 text-[#1f883d]" />
            Code Dependencies ({visibleNodes.length} items · {filteredEdges.length} links)
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            {['all', 'calls', 'imports', 'inherits', 'tests'].map((kind) => (
              <button
                key={kind}
                type="button"
                onClick={() => setEdgeFilter(kind)}
                className={`px-2.5 py-1 rounded-md border font-mono cursor-pointer transition-colors ${
                  edgeFilter === kind
                    ? 'bg-[#1f2328] border-[#1f2328] text-white'
                    : 'bg-[#f6f8fa] border-[#d1d9e0] text-[#59636e] hover:text-[#1f2328]'
                }`}
              >
                {kind}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-lg bg-[#f6f8fa] border border-[#d1d9e0] overflow-hidden">
          <svg viewBox="0 0 760 440" className="w-full h-[420px]">
            <defs>
              <marker
                id="arrow"
                viewBox="0 0 10 10"
                refX="18"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#59636e" />
              </marker>
            </defs>

            {filteredEdges.map((edge, idx) => {
              const s = nodePos.get(edge.source);
              const t = nodePos.get(edge.target);
              if (!s || !t) return null;
              const highlighted =
                activeNode && (edge.source === activeNode.id || edge.target === activeNode.id);
              return (
                <line
                  key={`${edge.source}-${edge.target}-${idx}`}
                  x1={s.x}
                  y1={s.y}
                  x2={t.x}
                  y2={t.y}
                  stroke={EDGE_COLORS[edge.edge_type] ?? '#59636e'}
                  strokeWidth={highlighted ? 2.2 : 1.1}
                  strokeOpacity={highlighted ? 0.95 : 0.4}
                  markerEnd="url(#arrow)"
                />
              );
            })}

            {visibleNodes.map((node) => {
              const selected = activeNode?.id === node.id;
              const fill =
                node.kind === 'file'
                  ? '#1f2328'
                  : node.kind === 'external'
                  ? '#8c959f'
                  : '#1f883d';
              return (
                <g
                  key={node.id}
                  onClick={() => setSelectedNodeId(node.id)}
                  className="cursor-pointer"
                >
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={selected ? 10 : 7}
                    fill={fill}
                    stroke={selected ? '#1f883d' : '#ffffff'}
                    strokeWidth={selected ? 3 : 2}
                  />
                  <text
                    x={node.x}
                    y={node.y + 18}
                    textAnchor="middle"
                    className="fill-[#1f2328] text-[9px] font-mono font-medium select-none"
                  >
                    {node.label.slice(0, 22)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="flex flex-wrap gap-4 text-[11px] font-mono text-[#59636e]">
          {Object.entries(EDGE_COLORS).map(([kind, color]) => (
            <span key={kind} className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
              {kind}
            </span>
          ))}
        </div>
      </div>

      {/* Node Inspector */}
      <div className="lg:col-span-4 rounded-xl border border-[#d1d9e0] bg-white p-4 space-y-4 shadow-xs">
        <h3 className="text-sm font-semibold text-[#1f2328]">Component Inspector</h3>
        {activeNode ? (
          <div className="space-y-3">
            <div className="p-3 rounded-lg bg-[#f6f8fa] border border-[#d1d9e0] space-y-1">
              <div className="font-mono text-xs font-semibold text-[#1a7f37]">{activeNode.id}</div>
              <div className="text-[11px] text-[#59636e]">
                Type: <span className="font-mono text-[#1f2328]">{activeNode.kind}</span>
                {activeNode.file_path && (
                  <>
                    {' '}
                    · File: <span className="font-mono text-[#1f2328]">{activeNode.file_path}</span>
                  </>
                )}
              </div>
            </div>

            <button
              type="button"
              onClick={() => onExplainSymbol(activeNode.label)}
              className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-[#1f883d] hover:bg-[#1a7f37] text-xs font-semibold text-white cursor-pointer transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Explain {activeNode.label}
            </button>

            <div className="space-y-1.5 max-h-64 overflow-y-auto">
              <div className="text-[11px] font-medium text-[#59636e]">
                Connections ({connectedEdges.length})
              </div>
              {connectedEdges.map((e, idx) => (
                <div
                  key={idx}
                  className="p-2 rounded-lg bg-[#f6f8fa] border border-[#d1d9e0] text-[11px] font-mono text-[#1f2328]"
                >
                  <span className="text-[#1a7f37] font-semibold">{e.source}</span>{' '}
                  <span className="text-[#59636e]">--[{e.edge_type}]--&gt;</span>{' '}
                  <span className="text-[#1f2328] font-semibold">{e.target}</span>
                  <div className="text-[10px] text-[#59636e] mt-0.5">
                    {e.source_file}:L{e.line_number}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <p className="text-xs text-[#59636e]">Click any node in the graph to inspect it.</p>
        )}
      </div>
    </div>
  );
};
