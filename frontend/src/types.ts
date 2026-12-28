export type FirstPickTeam = "My Team" | "Enemy Team";

export const WARFARE_RULE_OPTIONS = ["ANY", "Special", "Support", "Defense", "Resistance"] as const;
export type WarfareRule = (typeof WARFARE_RULE_OPTIONS)[number];

export type Hero = {
  code: string;
  name: string;
  name_en?: string;
  name_zh?: string;
  role: string;
  element: string;
  appearance_count: number;
  avatar_url: string;
  element_icon_url: string;
  role_icon_url: string;
};

export type RecommendationResponse = {
  planned_ban?: string;
  suggested_ban?: string;
  suggested_pick?: string;
  suggested_against?: string;
  top_10_heroes: string[];
  /** Pick phase: softmax×100 = model % for next lock. Ban phase: sharpened relative priority among enemy picks. Preban: % share of all historical pre-ban occurrences (heroes sum to ~100% across full data). */
  top_10_rates?: number[];
  recommendations?: PrebanRecommendation[];
  /** After both teams lock 5: ranked enemy bans; rates are display priority among enemy picks only (~100%). */
  phase?: "preban" | "pick" | "ban";
};

export type PrebanRecommendation = {
  hero_id: string;
  normalized_preban_rate: number;
};
