import { useEffect, useState, type FormEvent } from 'react'
import { Layers2, LoaderCircle, LockKeyhole, Mail, ShieldCheck } from 'lucide-react'
import { api, type User } from './lib/api'

export default function AuthGate({ children }: { children: (user: User, signOut: () => Promise<void>) => React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [checking, setChecking] = useState(true)
  const [registering, setRegistering] = useState(false)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api.me().then(setUser).catch(() => setUser(null)).finally(() => setChecking(false))
  }, [])

  async function submit(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const signedIn = registering ? await api.register(email, password) : await api.login(email, password)
      setUser(signedIn)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not sign in.')
    } finally { setBusy(false) }
  }

  async function signOut() {
    try { await api.logout() } finally { setUser(null) }
  }

  if (user) return children(user, signOut)
  return <main className="auth-shell">
    <section className="auth-card" aria-busy={checking || busy}>
      <div className="auth-brand"><div className="auth-brand-mark"><Layers2 size={19} /></div><div>SDS<span>.</span><small>SAFETY DATA WORKSPACE</small></div></div>
      {checking ? <div className="auth-loading"><LoaderCircle className="spin" size={21} /> Checking your session…</div> : <>
        <div className="auth-icon"><ShieldCheck size={21} /></div>
        <p className="auth-eyebrow">PRIVATE LOCAL WORKSPACE</p>
        <h1>{registering ? 'Create your account' : 'Welcome back'}</h1>
        <p className="auth-intro">{registering ? 'Set up an account to access your SDS library.' : 'Sign in to continue to your safety data library.'}</p>
        <form className="auth-form" onSubmit={submit}>
          <label>Email address<span className="auth-input"><Mail size={15} /><input type="email" value={email} onChange={event => setEmail(event.target.value)} autoComplete="email" placeholder="you@example.com" required maxLength={254} /></span></label>
          <label>Password<span className="auth-input"><LockKeyhole size={15} /><input type="password" value={password} onChange={event => setPassword(event.target.value)} autoComplete={registering ? 'new-password' : 'current-password'} placeholder={registering ? 'At least 10 characters' : 'Enter your password'} required minLength={registering ? 10 : 1} maxLength={128} /></span></label>
          {error && <div className="auth-error" role="alert">{error}</div>}
          <button className="auth-submit" type="submit" disabled={busy}>{busy && <LoaderCircle className="spin" size={16} />}{registering ? 'Create account' : 'Sign in'}</button>
        </form>
        <p className="auth-switch">{registering ? 'Already have an account?' : 'New to this workspace?'} <button type="button" onClick={() => { setRegistering(!registering); setError('') }}>{registering ? 'Sign in' : 'Create an account'}</button></p>
        <div className="auth-privacy"><ShieldCheck size={14} /><span>Passwords are stored as secure hashes. Your library stays on this device.</span></div>
      </>}
    </section>
  </main>
}
