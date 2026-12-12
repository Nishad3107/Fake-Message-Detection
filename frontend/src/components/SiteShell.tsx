import { ReactNode } from 'react'
import { ArrowUpRight } from 'lucide-react'

export type Route = 'home' | 'analyze' | 'dashboard' | 'methodology' | 'results' | 'ethics'

export function navigate(route: Route) {
  window.history.pushState({}, '', route === 'home' ? '/' : `/#${route}`)
  window.dispatchEvent(new PopStateEvent('popstate'))
}

export function SiteShell({ route, onNavigate, children }: { route: Route; onNavigate: (route: Route) => void; children: ReactNode }) {
  const links: [Route, string][] = [['home', 'Overview'], ['analyze', 'Analyze'], ['dashboard', 'History'], ['methodology', 'Methodology'], ['results', 'Results']]
  return <div className="min-h-screen bg-[#f6f0e5] text-[#231815]"><header className="tathya-site-header"><div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-4 sm:px-8"><button onClick={() => onNavigate('home')} className="tathya-site-logo" aria-label="Go to Tathya home"><img src="/brand/tathya-mark-transparent.png" alt="" /><span>Tathya</span></button><nav className="hidden items-center gap-6 text-sm font-medium lg:flex" aria-label="Main navigation">{links.map(([key, label]) => <button key={key} onClick={() => onNavigate(key)} className={`tathya-nav-link ${route === key ? 'is-active' : ''}`}>{label}</button>)}</nav><button onClick={() => onNavigate('analyze')} className="tathya-header-cta">Analyze a claim <ArrowUpRight size={15} /></button></div><nav className="tathya-mobile-nav lg:hidden" aria-label="Mobile navigation">{links.map(([key, label]) => <button key={key} onClick={() => onNavigate(key)} className={route === key ? 'is-active' : ''}>{label}</button>)}</nav></header>{children}<footer className="tathya-footer"><div className="mx-auto flex max-w-7xl flex-col gap-4 px-5 py-8 text-xs sm:px-8 md:flex-row md:items-center md:justify-between"><p>Tathya · Evidence. Context. Clarity.</p><div className="flex gap-5"><button onClick={() => onNavigate('methodology')}>Methodology</button><button onClick={() => onNavigate('results')}>Research results</button><button onClick={() => onNavigate('ethics')}>Privacy & ethics</button><span>© 2026 Tathya</span></div></div></footer></div>
}
