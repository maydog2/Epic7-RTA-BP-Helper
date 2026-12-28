import { getHeroName, type CurrentDraftStep, type DraftPick } from "../draftLogic";
import { t, type AppLanguage } from "../i18n";
import type { Hero } from "../types";
import { HeroAvatar } from "./HeroAvatar";
import { MaterialSymbol } from "./MaterialSymbol";
import { TeamPanel } from "./TeamPanel";

export type DraftPanelLabels = {
  draft: string;
  undo: string;
  resetDraft: string;
  preban: string;
  pick: string;
  ally: string;
  enemy: string;
  allyPrebanSlot: string;
  enemyPrebanSlot: string;
  emptySlot: string;
  banned: string;
  allyPrebanFirstPickSuffix: string | null;
};

export function DraftPanel(props: {
  userPrebans: DraftPick[];
  enemyPrebans: DraftPick[];
  userPicks: DraftPick[];
  enemyPicks: DraftPick[];
  heroLookup: Map<string, Hero>;
  heroByCode: Map<string, Hero>;
  language: AppLanguage;
  canUndo: boolean;
  onUndo: () => void;
  canReset: boolean;
  onReset: () => void;
  selectedBanCodes: Set<string>;
  plannedBan: string | null;
  suggestedBan: string | null;
  followUp: { name: string; hint: string } | null;
  canPlanBan: boolean;
  onPlanBan: (code: string | null) => void;
  currentDraftStep: CurrentDraftStep;
  labels: DraftPanelLabels;
}) {
  return (
    <section className="draft-panel">
      <div className="panel-heading draft-heading">
        <div className="draft-heading-start">
          <h2 className="panel-title">{props.labels.draft}</h2>
          <button
            type="button"
            className="panel-link-button draft-reset-button"
            onClick={props.onReset}
            disabled={!props.canReset}
            aria-label={props.labels.resetDraft}
            title={props.labels.resetDraft}
          >
            <MaterialSymbol name="refresh" className="draft-action-icon" />
            <span className="draft-action-label">{props.labels.resetDraft}</span>
          </button>
        </div>
        <button
          type="button"
          className="panel-link-button draft-undo-button"
          onClick={props.onUndo}
          disabled={!props.canUndo}
          aria-label={props.labels.undo}
          title={props.labels.undo}
        >
          <MaterialSymbol name="undo" className="draft-action-icon" />
          <span className="draft-action-label">{props.labels.undo}</span>
        </button>
      </div>
      <div className="preban-section">
        <span>{props.labels.preban}</span>
        <div className="preban-columns">
          <div className="preban-column">
            <strong>
              {props.labels.ally}
              {props.labels.allyPrebanFirstPickSuffix ? (
                <span className="preban-ally-first-pick-suffix">
                  {props.labels.allyPrebanFirstPickSuffix}
                </span>
              ) : null}
            </strong>
            <div className="preban-slots">
              {Array.from({ length: 2 }, (_, index) => {
                const preban = props.userPrebans[index];
                const hero = preban ? props.heroByCode.get(preban.code) : null;
                const isCurrentStep =
                  props.currentDraftStep?.phase === "preban" &&
                  props.currentDraftStep.team === "user" &&
                  props.currentDraftStep.slotIndex === index;

                return (
                  <div
                    className={`pick-slot preban-slot${preban ? " filled" : ""}${isCurrentStep ? " current-step" : ""}`}
                    key={preban?.code ?? index}
                    title={
                      preban
                        ? getHeroName(props.heroLookup, preban.code, props.language)
                        : props.labels.allyPrebanSlot
                    }
                  >
                    {hero && (
                      <HeroAvatar
                        hero={hero}
                        displayName={getHeroName(props.heroLookup, preban.code, props.language)}
                        size="small"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
          <div className="preban-column">
            <strong>{props.labels.enemy}</strong>
            <div className="preban-slots">
              {Array.from({ length: 2 }, (_, index) => {
                const preban = props.enemyPrebans[index];
                const hero = preban ? props.heroByCode.get(preban.code) : null;
                const isCurrentStep =
                  props.currentDraftStep?.phase === "preban" &&
                  props.currentDraftStep.team === "enemy" &&
                  props.currentDraftStep.slotIndex === index;

                return (
                  <div
                    className={`pick-slot preban-slot${preban ? " filled" : ""}${isCurrentStep ? " current-step" : ""}`}
                    key={preban?.code ?? index}
                    title={
                      preban
                        ? getHeroName(props.heroLookup, preban.code, props.language)
                        : props.labels.enemyPrebanSlot
                    }
                  >
                    {hero && (
                      <HeroAvatar
                        hero={hero}
                        displayName={getHeroName(props.heroLookup, preban.code, props.language)}
                        size="small"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
      <span className="section-label">{props.labels.pick}</span>
      {(props.canPlanBan || props.plannedBan) && (
        <div className="ban-plan" aria-live="polite">
          <MaterialSymbol name="flag" />
          {props.plannedBan ? (
            <>
              <div>
                <strong>{t(props.language, "plannedBan")}</strong>
                <span>{getHeroName(props.heroLookup, props.plannedBan, props.language)}</span>
              </div>
              <button
                type="button"
                aria-label={t(props.language, "clearPlan")}
                title={t(props.language, "clearPlan")}
                onClick={() => props.onPlanBan(null)}
              >
                <MaterialSymbol name="close" />
              </button>
            </>
          ) : props.suggestedBan ? (
            <button
              type="button"
              className="accept-ban"
              title={props.followUp?.hint}
              aria-description={props.followUp?.hint}
              onClick={() => props.onPlanBan(props.suggestedBan)}
            >
              {props.followUp ? (
                <span className="ban-pick-pair">
                  <strong>Ban</strong>
                  <span>{getHeroName(props.heroLookup, props.suggestedBan, props.language)}</span>
                  <strong>Pick</strong>
                  <span>{props.followUp.name}</span>
                </span>
              ) : (
                <span className="ban-suggestion-copy">
                  <strong>{t(props.language, "suggestedBan")}</strong>
                  <span>{getHeroName(props.heroLookup, props.suggestedBan, props.language)}</span>
                  <small>{t(props.language, "otherBan")}</small>
                </span>
              )}
              <span className="accept-ban-label">{t(props.language, "acceptBan")}</span>
            </button>
          ) : (
            <span>{t(props.language, "planHint")}</span>
          )}
        </div>
      )}
      <div className="team-columns">
        <TeamPanel
          title={props.labels.ally}
          team="user"
          picks={props.userPicks}
          heroLookup={props.heroLookup}
          heroByCode={props.heroByCode}
          language={props.language}
          selectedBanCodes={props.selectedBanCodes}
          currentDraftStep={props.currentDraftStep}
          emptySlotLabel={props.labels.emptySlot}
          bannedLabel={props.labels.banned}
        />
        <TeamPanel
          title={props.labels.enemy}
          team="enemy"
          plannedBan={props.plannedBan}
          suggestedBan={props.suggestedBan}
          onPlanBan={props.canPlanBan ? props.onPlanBan : undefined}
          picks={props.enemyPicks}
          heroLookup={props.heroLookup}
          heroByCode={props.heroByCode}
          language={props.language}
          selectedBanCodes={props.selectedBanCodes}
          currentDraftStep={props.currentDraftStep}
          emptySlotLabel={props.labels.emptySlot}
          bannedLabel={props.labels.banned}
        />
      </div>
    </section>
  );
}
