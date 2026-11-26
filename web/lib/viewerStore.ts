"use client";
import { create } from "zustand";

export interface PartInfo {
  id: string; // node name, e.g. "part_00"
  index: number;
  faceCount: number | null;
  areaFrac: number | null;
}

interface ViewerState {
  explode: number; // slider target 0..1
  selected: string | null;
  hovered: string | null;
  parts: PartInfo[];
  setExplode: (t: number) => void;
  select: (id: string | null) => void;
  hover: (id: string | null) => void;
  setParts: (parts: PartInfo[]) => void;
  reset: () => void;
}

export const useViewer = create<ViewerState>((set) => ({
  explode: 0,
  selected: null,
  hovered: null,
  parts: [],
  setExplode: (explode) => set({ explode }),
  select: (selected) => set({ selected }),
  hover: (hovered) => set({ hovered }),
  setParts: (parts) => set({ parts }),
  reset: () => set({ explode: 0, selected: null, hovered: null, parts: [] }),
}));
