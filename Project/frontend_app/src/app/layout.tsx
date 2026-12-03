import { type Metadata } from 'next'
import { ClerkProvider } from '@clerk/nextjs'
import { Geist, Geist_Mono } from 'next/font/google'
import './globals.css'

const geistSans = Geist({
  variable: '--font-geist-sans',
  subsets: ['latin'],
})

const geistMono = Geist_Mono({
  variable: '--font-geist-mono',
  subsets: ['latin'],
})

export const metadata: Metadata = {
  title: 'Demistify',
  description: 'Turn codebases and documentation into searchable, interactive concept maps.',
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  // No signInUrl/signUpUrl: the app never routes to a dedicated sign-in page.
  // Auth is handled entirely by the modal <SignInButton>/<SignUpButton> on the
  // landing page, so Clerk's default (no redirect target) is correct. Setting
  // signInUrl='/signIn' here previously pointed at a route that was never
  // created — middleware's auth.protect() would redirect there and 404 for
  // anyone hitting /dashboard while signed out.
  return (
    <ClerkProvider afterSignOutUrl='/'>
      <html lang="en">
        <body className={`${geistSans.variable} ${geistMono.variable} antialiased`}>
          {children}
        </body>
      </html>
    </ClerkProvider>
  )
}
