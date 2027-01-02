import {
  BAN_PROTECTED_SLOT_INDEX,
  getHeroName,
  MAX_TEAM_SIZE,
  type CurrentDraftStep,
  type DraftPick,
  type Team,
} from "../draftLogic";
import { t, type AppLanguage } from "../i18n";
import type { Hero } from "../types";
import { HeroAvatar } from "./HeroAvatar";

export function TeamPanel(props: {
  title: string;
  team: Team;
  picks: DraftPick[];
  heroLookup: Map<string, Hero>;
  heroByCode: Map<string, Hero>;
  language: AppLanguage;
  selectedBanCodes: Set<string>;
  banPreviewHero?: string;
  suggestedBanHero?: string;
  onToggleBanPreview?: (code: string) => void;
  currentDraftStep: CurrentDraftStep;
  emptySlotLabel: string;
  bannedLabel: string;
}) {
  const slots = Array.from({ length: MAX_TEAM_SIZE }, (_, index) => ({
    pick: props.picks[index],
    isBanProtected: index === BAN_PROTECTED_SLOT_INDEX,
    isCurrentStep:
      props.currentDraftStep?.phase === "pick" &&
      props.currentDraftStep.team === props.team &&
      props.currentDraftStep.slotIndex === index,
  }));

  return (
    <section className="team-column">
      <div className="panel-heading">
        <h2>{props.title}</h2>
      </div>

      <div className="pick-list">
        {slots.map((slot, index) => {
          const hero = slot.pick ? props.heroByCode.get(slot.pick.code) : null;
          const showBanMark = Boolean(slot.pick && props.selectedBanCodes.has(slot.pick.code));
          const showPreview = Boolean(hero && hero.code === props.banPreviewHero && !showBanMark);
          const suggested = hero && hero.code === props.suggestedBanHero;
          const togglePreview = !slot.isBanProtected && props.team === "enemy" ? props.onToggleBanPreview : undefined;
          return (
            <div
              className={`pick-slot${slot.pick ? " filled" : ""}${slot.isBanProtected ? " ban-protected" : ""}${slot.isCurrentStep ? " current-step" : ""}`}
              key={slot.pick?.code ?? index}
              title={
                slot.pick
                  ? getHeroName(props.heroLookup, slot.pick.code, props.language)
                  : props.emptySlotLabel
              }
            >
              {hero ? (
                <div className={`pick-slot-hero${showBanMark ? " banned" : ""}${showPreview ? " ban-preview" : ""}`}>
                  <HeroAvatar
                    hero={hero}
                    displayName={getHeroName(props.heroLookup, slot.pick!.code, props.language)}
                    size="small"
                  />
                  {togglePreview && (
                    <button
                      type="button"
                      className="ban-preview-toggle"
                      aria-pressed={showPreview}
                      aria-label={`${t(props.language, suggested ? "banHintAction" : "banPreview")} · ${hero.name}`}
                      title={`${t(props.language, suggested ? "banHintAction" : showPreview ? "cancelBanPreview" : "banPreview")} · ${hero.name}`}
                      onClick={() => togglePreview(hero.code)}
                    >
                      {suggested && <span className="ban-hint">{t(props.language, "banHint")}</span>}
                    </button>
                  )}
                  {(showBanMark || showPreview) && (
                    <span
                      className={showBanMark ? "pick-slot-ban-badge" : "pick-slot-ban-preview"}
                      role="img"
                      aria-label={showBanMark ? props.bannedLabel : t(props.language, "banPreview")}
                      title={showBanMark ? props.bannedLabel : t(props.language, "banPreview")}
                    >
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" aria-hidden="true">
                        <circle cx="12" cy="12" r="9" />
                        <path d="M6 18 L18 6" />
                      </svg>
                    </span>
                  )}
                </div>
              ) : null}
              {slot.isBanProtected && (
                <span
                  className="protected-badge"
                  title={t(props.language, "protectedPick")}
                  role="img"
                  aria-label={t(props.language, "protectedPick")}
                >
                  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                    <path d="M12 1 3 5v6c0 5 3.7 9.6 9 12 5.3-2.4 9-7 9-12V5Z" />
                    <path d="m7.5 11.5 3 3 6-6" fill="none" stroke="var(--bg-main)" strokeWidth="2.4" />
                  </svg>
                </span>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
